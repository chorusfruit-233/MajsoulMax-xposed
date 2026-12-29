package main

import (
	"encoding/json"
	"os"
	"reflect"
	"slices"
	"testing"
)

func TestReconnectKeepsConfirmedHandAcrossLateAndRepeatedActions(t *testing.T) {
	var r round
	a := eastThree()
	a.Step = 121
	step(t, &r, a)
	draw := action{Name: "draw", Seat: 0, Tile: "7p", Left: new(9), Step: 121}
	discard := action{Name: "discard", Seat: 0, Tile: "7m", Step: 122}
	other := action{Name: "draw", Seat: 1, Left: new(8), Step: 123}
	for _, v := range []action{{Name: "recovering"}, {Name: "recovering", Step: 123}, other, other, {Name: "restore", Actions: []action{discard}}} {
		if got := r.receive(v); !got.Idle || got.Waits != "" || got.Context != "" || r.p != nil {
			t.Fatal(v, got)
		}
	}
	got := step(t, &r, action{Name: "restore", Step: 123, Actions: []action{draw, discard}})
	if r.step != 123 || r.p.LeftDrawTilesCount != 8 || r.p.HandTiles34[15] != 1 || r.p.HandTiles34[6] != 0 || len(r.p.DiscardTiles) != 5 || got.Context != "东三局" {
		t.Fatal(r.p, got)
	}
	before := r.analysisCopy()
	step(t, &r, action{Name: "restore", Step: 123, Actions: []action{draw, discard}})
	if !slices.Equal(before.p.LeftTiles34, r.p.LeftTiles34) || !slices.Equal(before.p.DiscardTiles, r.p.DiscardTiles) {
		t.Fatal(r.p)
	}
}

func TestReconnectEmptyAckRequestCursorAndNextLiveStep(t *testing.T) {
	var r round
	a := start(waitingHand, 1)
	opening := step(t, &r, a)
	r.update(action{Name: "recovering"})
	if got := step(t, &r, action{Name: "resume", Since: new(35), Step: 35}); got != opening {
		t.Fatal(got)
	}
	r.update(action{Name: "recovering"})
	draw := action{Name: "draw", Tile: "7z", Seat: 1, Step: 35, Left: new(65)}
	got := step(t, &r, draw)
	if got.Heading != "打 红中" {
		t.Fatal(got)
	}
	step(t, &r, a)
	r.update(action{Name: "recovering"})
	if restored := step(t, &r, action{Name: "restore", Since: new(35), Step: 36, Actions: []action{draw}}); restored != got {
		t.Fatal(restored)
	}
	r.update(action{Name: "recovering"})
	if lost := r.receive(action{Name: "resume", Step: 38}); !lost.Idle {
		t.Fatal(lost)
	}
	step(t, &r, action{Name: "restore", Step: 38, Actions: []action{{Name: "discard", Seat: 1, Tile: "7z", Step: 36}, {Name: "draw", Seat: 2, Step: 37}}})
}

func TestGapBeforeAuthAndRetransmittedDraw(t *testing.T) {
	var r round
	a := start(waitingHand, 1)
	a.Step = 11
	step(t, &r, a)
	draw := action{Name: "draw", Seat: 1, Tile: "7z", Left: new(68), Step: 12}
	step(t, &r, draw)
	late := action{Name: "draw", Seat: 2, Left: new(67), Step: 14}
	if got := r.receive(late); !got.Idle || r.p != nil {
		t.Fatal(got)
	}
	r.update(action{Name: "recovering"})
	if got := r.receive(draw); !got.Idle {
		t.Fatal(got)
	}
	step(t, &r, action{Name: "restore", Step: 15, Actions: []action{draw, {Name: "discard", Seat: 1, Tile: "7z", Step: 13}}})
	if r.step != 14 || r.p.LeftDrawTilesCount != 67 || len(r.p.DiscardTiles) != 1 {
		t.Fatal(r.p)
	}
}

func TestReconnectCannotCrossGameBoundary(t *testing.T) {
	for _, name := range []string{"end", "reset", "sync", "unsupported"} {
		var r round
		a := eastThree()
		a.Step = 78
		step(t, &r, a)
		r.update(action{Name: "recovering"})
		r.update(action{Name: name})
		if r.recovery != nil || r.p != nil {
			t.Fatal(name)
		}
		got := r.receive(action{Name: "restore", Since: new(78), Actions: []action{{Name: "draw", Seat: 0, Tile: "7p", Step: 78}}})
		if !got.Idle || r.p != nil || got.Waits != "" {
			t.Fatal(got)
		}
		step(t, &r, start(waitingHand, 1))
		if r.me != 1 || len(r.p.Melds) > 0 || r.recovery != nil {
			t.Fatal(r.p)
		}
	}
}

func TestToLuaReentryMatchesContinuousNeuralReplay(t *testing.T) {
	data, err := os.ReadFile("testdata/reentry.json")
	if err != nil {
		t.Fatal(err)
	}
	var events []action
	if err = json.Unmarshal(data, &events); err != nil {
		t.Fatal(err)
	}
	var r, direct round
	for _, a := range events {
		r.update(a)
		switch a.Name {
		case "reset", "recovering":
			if r.p != nil || !r.current(nil).Idle {
				t.Fatal("exposed a stale hand", a)
			}
			continue
		case "resume":
		case "restore":
			for _, v := range a.Actions {
				direct.apply(v)
			}
		default:
			direct.apply(a)
		}
		if r.p == nil || !reflect.DeepEqual(r.p, direct.p) || !reflect.DeepEqual(r.replay(), direct.replay()) {
			t.Fatal(a, r.p, direct.p)
		}
	}
	if r.step != 11 || r.me != 1 || len(r.history) != 11 || r.p.LeftDrawTilesCount != 64 ||
		r.p.HandTiles34[32] != 1 || len(r.p.DiscardTiles) != 1 || r.mortalInput() == nil {
		t.Fatal(r.step, r.me, len(r.history), r.p)
	}
}

// Disconnect after every possible cut. In one variant the game exposes
// only typed callbacks (no sequence fields on requests, replies or actions).
func TestRepeatedDisconnectAtEveryBoundary(t *testing.T) {
	sanma := start("123456p34678s55z4z", 0)
	sanma.Players, sanma.Left, sanma.Doras, sanma.Scores = 3, new(54), []string{"8p"}, []int{35000, 35000, 35000}
	sanma.CanNorth = true
	yonma := start(waitingHand, 1)
	yonma.Doras, yonma.Scores = []string{"4s"}, []int{25000, 25000, 25000, 25000}
	for _, line := range [][]action{
		{sanma, {Name: "north"}, {Name: "draw", Tile: "7z", Left: new(53)}, {Name: "discard", Tile: "7z"},
			{Name: "draw", Seat: 1, Left: new(52)}, {Name: "discard", Seat: 1, Tile: "9p"},
			{Name: "draw", Seat: 2, Left: new(51)}, {Name: "discard", Seat: 2, Tile: "8s"}, {Name: "draw", Tile: "1s", Left: new(50)}},
		{yonma, {Name: "discard", Seat: 0, Tile: "9p"}, {Name: "draw", Seat: 1, Tile: "7z", Left: new(68)},
			{Name: "discard", Seat: 1, Tile: "7z", Tsumogiri: true}, {Name: "draw", Seat: 2, Left: new(67)},
			{Name: "discard", Seat: 2, Tile: "1m"}, {Name: "draw", Seat: 3, Left: new(66)}, {Name: "discard", Seat: 3, Tile: "7s"}},
	} {
		for _, mode := range []string{"numbered", "no-headers", "no-cursors", "no-numbers", "zero"} {
			for cut := 1; cut < len(line); cut++ {
				var direct, recovered round
				var rows []action
				for i, v := range line {
					if mode != "no-numbers" {
						v.Step = i + 10
						if mode == "zero" {
							v.Step, v.Numbered = i, true
						}
					}
					direct.update(v)
					if i < cut {
						recovered.update(v)
					} else {
						if mode == "no-headers" || mode == "no-cursors" {
							v.Step = 0
						}
						rows = append(rows, v)
					}
				}
				recovered.update(action{Name: "recovering"})
				batch := action{Name: "restore", Actions: rows}
				if mode == "no-headers" {
					batch.Since, batch.Step = new(cut+10), len(line)+10
				}
				recovered.update(batch)
				recovered.update(action{Name: "recovering"})
				recovered.update(batch) // same delta resent during a second outage
				recovered.update(action{Name: "recovering"})
				recovered.update(action{Name: "resume"})
				if recovered.p == nil || !reflect.DeepEqual(recovered.p, direct.p) || recovered.step != direct.step ||
					recovered.rivals != direct.rivals || recovered.nextSeat != direct.nextSeat ||
					!reflect.DeepEqual(recovered.replay(), direct.replay()) {
					t.Fatalf("%d players %s cut %d: step %d vs %d, held %v", line[0].Players, mode, cut, recovered.step, direct.step, recovered.recovery != nil)
				}
			}
		}
	}
}

func TestInvalidStepCanBeRepairedWithoutAnotherDeal(t *testing.T) {
	for _, bad := range []string{"live", "delta", "snapshot", "parser"} {
		var r round
		a := eastThree()
		a.Step = 121
		r.update(a)
		before := r.analysisCopy()
		broken := action{Name: "draw", Step: 121, Seat: 0, Tile: "x", Left: new(9)}
		valid := broken
		valid.Tile = "7p"
		tail := action{Name: "discard", Step: 122, Seat: 0, Tile: "7m"}
		switch bad {
		case "live":
			r.update(broken)
		case "delta":
			r.update(action{Name: "restore", Step: 123, Actions: []action{broken, tail}})
		case "snapshot":
			a.Snapshot.Table = nil
			r.update(a)
		case "parser":
			r.update(action{Name: "missing"})
		}
		r.update(action{Name: "resume"})
		if r.p != nil || r.recovery == nil || !reflect.DeepEqual(r.recovery.base.p, before.p) {
			t.Fatal("invalid row lost or exposed the hand", bad)
		}
		r.update(tail)
		if r.p != nil {
			t.Fatal("skipped the invalid draw", bad)
		}
		r.update(action{Name: "restore", Step: 123, Actions: []action{valid}})
		if r.p == nil || r.p.LeftDrawTilesCount != 9 || r.step != 122 || len(r.p.DiscardTiles) != 5 {
			t.Fatal("repaired draw did not release the queued discard", bad)
		}
	}
}

func TestPartialSnapshotWithGoodDeltaAndCursorArrivingLate(t *testing.T) {
	var r round
	r.update(eastThree())
	r.update(action{Name: "recovering"})
	r.update(action{Name: "discard", Step: 122, Seat: 0, Tile: "7m"})
	if r.recovery == nil || len(r.recovery.rows) != 1 {
		t.Fatal("dropped a live callback before cursor")
	}
	r.update(action{Name: "restore", Since: new(121), Step: 122, Snapshot: &tableSnapshot{}, Actions: []action{
		{Name: "draw", Seat: 0, Tile: "7p", Left: new(9)},
	}})
	if r.p == nil || r.step != 122 || len(r.p.DiscardTiles) != 5 {
		t.Fatal(r.p, r.step)
	}
}

func TestGappedFullReplayHidesStaleSuggestions(t *testing.T) {
	var r round
	a := start(waitingHand, 1)
	a.Numbered = true
	r.update(action{Name: "restore", Step: 3, Actions: []action{a, {Name: "draw", Step: 2, Seat: 1, Tile: "7z", Left: new(68)}}})
	if r.p != nil || r.recovery == nil {
		t.Fatal("a draw jumped over a missing discard")
	}
	r.update(action{Name: "discard", Step: 1, Seat: 0, Tile: "8s"})
	if r.p == nil || r.step != 2 || r.drawn != "7z" {
		t.Fatal(r.step, r.drawn)
	}
}

func TestSnapshotAtSamePositionKeepsNeuralHistory(t *testing.T) {
	var r round
	a := start(waitingHand, 1)
	a.Scores, a.Doras, a.Step = []int{25000, 25000, 25000, 25000}, []string{"4s"}, 11
	r.update(a)
	r.update(action{Name: "discard", Seat: 0, Tile: "1z", Step: 12})
	r.update(action{Name: "recovering"})
	s := &tableSnapshot{a, make([]seatSnapshot, 4)}
	s.Table[0].River = []string{"1z"}
	r.update(action{Name: "restore", Step: 13, Snapshot: s})
	if len(r.history) != 2 {
		t.Fatal("lost history on an identical checkpoint")
	}
	s.Table[0].River = []string{"2z"}
	r.update(action{Name: "restore", Step: 13, Snapshot: s})
	if r.p == nil || r.history != nil {
		t.Fatal("inherited a conflicting history")
	}
}

func TestEmptyReplyWithoutRequestEstablishesOnlyAnUnknownCursor(t *testing.T) {
	var r round
	r.update(eastThree())
	r.update(action{Name: "recovering"})
	r.update(action{Name: "resume", Step: 121})
	if r.p == nil || r.step != 120 {
		t.Fatal(r.step, r.p)
	}
	r.update(action{Name: "recovering"})
	r.update(action{Name: "resume", Since: new(122)})
	if r.p != nil {
		t.Fatal("an empty reply ignored a known gap")
	}
	r.update(action{Name: "draw", Seat: 0, Tile: "7p", Left: new(9)})
	if r.p == nil || r.step != 121 || r.drawn != "7p" {
		t.Fatal(r.p, r.step)
	}
}

func TestLateFullRepliesCannotRollBackLivePlayOrHideNewDeals(t *testing.T) {
	a := start(waitingHand, 1)
	a.Step = 10
	full := action{Name: "restore", Step: 12, Actions: []action{a, {Name: "discard", Seat: 0, Tile: "8p", Step: 11}}}
	var r round
	r.update(full)
	r.update(action{Name: "recovering"})
	r.update(action{Name: "draw", Seat: 1, Tile: "7z", Step: 12, Left: new(68)})
	r.update(full)
	if r.step != 12 || r.drawn != "7z" {
		t.Fatal("late reply reverted the live draw", r.step)
	}
	r.update(action{Name: "recovering"})
	r.update(action{Name: "draw", Seat: 2, Step: 14, Left: new(67)})
	full.Actions = append(full.Actions, action{Name: "draw", Seat: 1, Tile: "7z", Step: 12, Left: new(68)}, action{Name: "discard", Seat: 1, Tile: "7z", Step: 13})
	full.Step = 14
	r.update(full)
	if r.step != 14 || r.p == nil || r.p.LeftDrawTilesCount != 67 {
		t.Fatal("lost live step after full restore", r.step)
	}
	b := start("123m456p678s55z35m", 1)
	b.Step = 1
	r.update(action{Name: "restore", Step: 2, Actions: []action{b}})
	if r.step != 1 || r.p.LeftDrawTilesCount != 69 || r.p.HandTiles34[4] != 1 {
		t.Fatal("ignored a new deal")
	}
}

func TestDuplicateSnapshotAfterLiveDraw(t *testing.T) {
	a := eastThree()
	a.Step = 121
	var r round
	r.update(a)
	r.update(action{Name: "draw", Seat: 0, Tile: "7p", Step: 121, Left: new(9)})
	r.update(a)
	if r.step != 121 || r.drawn != "7p" || r.p == nil {
		t.Fatal(r.step, r.drawn)
	}
}

func TestRecoveryNotesExplainHeldHandAndGapWithoutShowingAdvice(t *testing.T) {
	var r round
	a := eastThree()
	a.Step = 41
	r.update(a)
	first := r.receive(action{Name: "recovering"})
	gap := r.receive(action{Name: "draw", Seat: 1, Step: 43, Left: new(8)})
	if !first.Idle || !gap.Idle || first.Note == gap.Note || first.Note == outOfSync.Note ||
		gap.Note == outOfSync.Note || first.Waits != "" || gap.Decision != "" || gap.Context != "" {
		t.Fatal(first, gap)
	}
}
