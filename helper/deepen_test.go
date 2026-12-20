package main

import (
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func preview(hand string) advice {
	b, _ := json.Marshal(action{Name: "practice", Hand: hand})
	var a advice
	if err := json.Unmarshal(process(b), &a); err != nil {
		panic(err)
	}
	return a
}

func TestCompletedHorizons(t *testing.T) {
	for _, hand := range []string{"12345678m246p568s", "2357m7789p469s157z", "123m345p67s5566z89m", "66z456p678s55z34m7z"} {
		start := time.Now()
		a := preview(hand)
		if a.Ticket == 0 || a.Depth != 2 {
			t.Fatal(a)
		}
		t.Log(hand, a.Heading, time.Since(start))
		previousDepth, previousWidth := a.Depth, 0
		for a.Ticket != 0 {
			a = nextLayer(t, a.Ticket)
			t.Log(a.Depth, a.Samples, a.Heading, a.Note, time.Since(start))
			if previousDepth < 17 {
				if a.Depth != previousDepth+1 || a.Samples > sampleBatch {
					t.Fatal("should reach the wall before widening", a)
				}
			} else if a.Depth != 17 || a.Samples <= previousWidth {
				t.Fatal("missing or repeated batch", a)
			}
			if (a.Depth == 17) != strings.Contains(a.Forecast, "至流局") {
				t.Fatal("premature or missing wall indication", a)
			}
			previousDepth, previousWidth = a.Depth, a.Samples
		}
		if a.Depth != 17 || a.Samples != maxSamples {
			t.Fatal(a)
		}
	}
}

func decode(t *testing.T, b []byte) advice {
	t.Helper()
	var a advice
	if err := json.Unmarshal(b, &a); err != nil {
		t.Fatal(err)
	}
	return a
}

func nextLayer(t *testing.T, ticket int64) advice {
	t.Helper()
	for {
		b := resume(ticket, maxSlice)
		if b == nil {
			t.Fatal("expired ticket")
		}
		if len(b) != 0 {
			return decode(t, b)
		}
	}
}

func TestInterruptedJobAndQueuedEvents(t *testing.T) {
	defer process([]byte(`{"name":"reset"}`))
	data, _ := json.Marshal(start("12345678m246p568s", 0))
	a := decode(t, process(data))
	if a.Ticket == 0 {
		t.Fatal(a)
	}
	// Consume one draw of a layer, then abandon it.
	if pending.step() || pending.cursor != 0 {
		t.Fatal("published incomplete work")
	}
	if b := consume([]byte(`{"name":"discard","seat":0,"tile":"8s"}`), true); b != nil {
		t.Fatal("obsolete event analyzed")
	}
	if pending.table != nil || resume(a.Ticket, maxSlice) != nil {
		t.Fatal("stale result")
	}
	b := decode(t, process([]byte(`{"name":"draw","seat":0,"tile":"7s","left":60}`)))
	if b.Ticket == 0 || live.p.HandTiles34[25] != 0 || live.p.HandTiles34[24] != 1 || len(live.p.DiscardTiles) != 1 {
		t.Fatal(b)
	}
	if resume(a.Ticket, 0) != nil || pending.ticket != b.Ticket {
		t.Fatal("stale cancellation killed latest job")
	}
	if resume(b.Ticket, 0) != nil || pending.table != nil || len(pending.paths) != 0 {
		t.Fatal("failed to release job")
	}
}

func TestHorizonLimitedByWallAndLegalChoices(t *testing.T) {
	defer process([]byte(`{"name":"reset"}`))
	for _, left := range []int{0, 1, 3, 4, 7, 8, 11, 12, 15, 16, 20, 40, 43, 44, 60, 64, 68, 69} {
		ev := start("12345678m246p568s", 0)
		data, _ := json.Marshal(ev)
		consume(data, true)
		live.p.LeftDrawTilesCount = left
		live.forbidden[25] = true
		var job search
		base := live.current(&job)
		if left < 12 {
			if job.limit != 0 {
				t.Fatal("searched past wall", left)
			}
			continue
		}
		if job.limit != left/4 || job.n < 1 {
			t.Fatal(left, base, job.limit)
		}
		for _, c := range job.choices[:job.n] {
			if c.discard == 25 {
				t.Fatal("forbidden tile reconsidered")
			}
		}
	}
	for _, hand := range []string{waitingHand + "7z", "11223344556677z", "123m", "19m19p19s1234567z"} {
		if got := preview(hand); got.Ticket != 0 {
			t.Fatal("unnecessary work", got)
		}
	}
}

func TestSlowDeviceFallbackHasNoPartialScores(t *testing.T) {
	var r round
	if !r.start(start("12345678m246p568s", 0)) {
		t.Fatal("start")
	}
	r.firstDeadline = time.Now().Add(-time.Second)
	var job search
	immediate := r.current(&job)
	if immediate.Depth != 1 || job.limit == 0 || immediate.Heading == "" {
		t.Fatal(immediate)
	}
	for _, c := range job.choices[:job.n] {
		if c.progress != 0 {
			t.Fatal(c)
		}
	}
	for !job.step() {
	}
	if job.result().Depth != 3 {
		t.Fatal("could not recover after slow start")
	}
}

func TestSampleLegalityAndIsolation(t *testing.T) {
	for _, hand := range []string{"12345678m246p568s", "0m38m567s23p11z#456p", "19m19p19s112345z2p", "111133455779p24z"} {
		a := preview(hand)
		if a.Ticket == 0 {
			t.Fatal(hand, a)
		}
		before, _ := json.Marshal(pending.table.p)
		base := pending.initial
		got := nextLayer(t, a.Ticket)
		if got.Depth != 3 {
			t.Fatal(got)
		}
		for i := 0; i < got.Samples; i++ {
			p := &pending.paths[i]
			remain := pending.unseen
			for j, tile := range p.order[:pending.limit] {
				if remain[tile] == 0 {
					t.Fatalf("%s: exhausted %d", hand, tile)
				}
				remain[tile]--
				if j == 2 && remain != p.left {
					t.Fatal("wrong simulated wall")
				}
			}
			for k, pos := range p.hands[:pending.n] {
				var ns [34]int
				for tile, n := range pos.tiles {
					ns[tile] = int(n)
					if n > 4 || n+p.left[tile] > 4 {
						t.Fatalf("impossible tile count %d %d", tile, n)
					}
				}
				for suit, n := range pos.red {
					if n > pos.tiles[9*suit+4] {
						t.Fatal("lost red five")
					}
				}
				want := newHand(ns[:], len(pending.table.p.Melds)).solve()
				if pos.shanten != want.shanten() || pos.shanten > base[k].shanten {
					t.Fatalf("inconsistent path %d %+v", want.shanten(), pos)
				}
			}
		}
		after, _ := json.Marshal(pending.table.p)
		if string(before) != string(after) || base != pending.initial {
			t.Fatal("mutated root")
		}
		_ = resume(a.Ticket, 0)
	}
}

func TestThreePlayerDeckAndCommonSafe(t *testing.T) {
	ev := start("19m124568p379s123z", 0)
	ev.Players = 3
	ev.Left = new(12)
	var r round
	if !r.start(ev) {
		t.Fatal("start")
	}
	var job search
	a := r.current(&job)
	if job.limit != 4 || job.total != 94 {
		t.Fatal(a, job.limit, job.total)
	}
	for _, tile := range job.deck[:job.total] {
		if tile > 0 && tile < 8 {
			t.Fatal(tile)
		}
	}
	r.rivals[1].ready = true
	r.rivals[1].safe[27] = true
	job.reset()
	a = r.current(&job)
	if job.n == 0 || job.choices[0].discard != 27 {
		t.Fatal(a, "missing safe East")
	}
	for _, c := range job.choices[:job.n] {
		if !job.risk.safe[c.discard] {
			t.Fatal(a, c)
		}
	}
}

func TestResultsDoNotDependOnSliceSize(t *testing.T) {
	run := func(budget time.Duration) []advice {
		a := preview("12345678m246p568s")
		var layers []advice
		for len(layers) < 4 {
			b := resume(a.Ticket, budget)
			if b == nil {
				t.Fatal("lost job")
			}
			if len(b) == 0 {
				continue
			}
			next := decode(t, b)
			next.Ticket = 0
			layers = append(layers, next)
		}
		resume(a.Ticket, 0)
		return layers
	}
	first, second := run(100*time.Microsecond), run(maxSlice)
	for i := range first {
		if first[i] != second[i] {
			t.Fatal(i, first[i], second[i])
		}
	}
}

func TestEquivalentHonorsPreserveValueWind(t *testing.T) {
	// East is both the round and seat wind. A fixed sample used to prefer
	// throwing it away on this hand purely by drawing West more often.
	a := preview("1135589m2p2477s13z")
	if a.Heading != "打 西风" || a.Ticket == 0 {
		t.Fatal(a)
	}
	for _, c := range pending.choices[:pending.n] {
		if c.discard == 27 {
			t.Fatal("dominated double wind discard", c)
		}
	}
	for a.Ticket != 0 {
		a = nextLayer(t, a.Ticket)
		if a.Heading == "打 东风" {
			t.Fatal(a)
		}
	}
}

func TestDeeperSearchCanChangeDiscard(t *testing.T) {
	a := preview("5699m149p1s344566z")
	if a.Heading != "打 四筒" || a.Ticket == 0 {
		t.Fatal(a)
	}
	for a.Ticket != 0 {
		a = nextLayer(t, a.Ticket)
	}
	if a.Depth != 17 || a.Heading != "打 西风" || a.Counts != "7 种 · 21 枚" {
		t.Fatal(a)
	}
}
