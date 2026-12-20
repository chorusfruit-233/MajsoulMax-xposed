package main

import (
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func TestWallMatchesSeatBySeatDraws(t *testing.T) {
	for _, players := range []int{3, 4} {
		for me := range players {
			for next := range players {
				a := start("19m124568p379s12z", me)
				a.Players, a.Dealer, a.Left = players, (next+players-1)%players, nil
				var r round
				if !r.start(a) {
					t.Fatal("start", a)
				}
				want := 0
				for left := 0; left <= openingWall(players); left++ {
					if left > 0 && (next+left-1)%players == me {
						want++
					}
					r.p.LeftDrawTilesCount = left
					if got := r.remainingDraws(); got != want {
						t.Fatalf("players=%d me=%d next=%d left=%d got %d want %d", players, me, next, left, got, want)
					}
				}
			}
		}
	}
}

func TestWallFollowsTurnChangesAndRestore(t *testing.T) {
	var r round
	a := start("19m124568p379s12z", 2)
	a.Left = new(5)
	// The current next seat is 1. An opponent's pon skips it.
	step(t, &r, a)
	if r.remainingDraws() != 1 {
		t.Fatal(r.remainingDraws())
	}
	discard := action{Name: "discard", Seat: 0, Tile: "5m"}
	pon := action{Name: "meld", Seat: 1, Mode: 1, Tiles: []string{"5m", "5m", "5m"}, Froms: []int{1, 1, 0}}
	step(t, &r, action{Name: "restore", Actions: []action{a, discard, pon}})
	if r.remainingDraws() != 2 {
		t.Fatal("lost partial rotation after pon")
	}
	step(t, &r, action{Name: "reach", Seat: 3})
	if r.remainingDraws() != 2 {
		t.Fatal("riichi changed next seat")
	}
	step(t, &r, action{Name: "kan", Seat: 1, Mode: 2, Tile: "5m"})
	if r.remainingDraws() != 1 || r.nextSeat != 1 {
		t.Fatal("replacement draw belongs to kan caller")
	}
	step(t, &r, action{Name: "draw", Seat: 1})
	if r.p.LeftDrawTilesCount != 4 || r.nextSeat != 2 {
		t.Fatal("omitted count must still consume the draw")
	}
	step(t, &r, action{Name: "draw", Seat: 2, Tile: "4z", Left: new(0)})
	if r.remainingDraws() != 0 || r.p.LeftDrawTilesCount != 0 {
		t.Fatal("zero was mistaken for a missing count")
	}
}

func TestReplacementDrawsAndOpeningWalls(t *testing.T) {
	var r round
	a := start("19m124568p379s124z", 0)
	a.Players, a.Left = 3, nil
	step(t, &r, a)
	if r.p.LeftDrawTilesCount != 54 || r.remainingDraws() != 18 {
		t.Fatal("sanma wall", r.p.LeftDrawTilesCount)
	}
	r.p.LeftDrawTilesCount = 1
	step(t, &r, action{Name: "north", Seat: 0})
	if r.remainingDraws() != 1 {
		t.Fatal("unseen replacement draw after extracting North")
	}
	a = start("5555m124568p379s1z", 0)
	a.Left = nil
	step(t, &r, a)
	if r.p.LeftDrawTilesCount != 69 || r.remainingDraws() != 17 {
		t.Fatal("dealer's first tile already dealt")
	}
	r.p.LeftDrawTilesCount = 1
	step(t, &r, action{Name: "kan", Seat: 0, Mode: 3, Tile: "5m"})
	if r.remainingDraws() != 1 {
		t.Fatal("lost own replacement draw after kan")
	}
}

func TestShortWallForecastsAndFixedWaits(t *testing.T) {
	var r round
	for left, depth := range map[int]int{0: 0, 1: 1, 4: 1, 5: 2, 8: 2, 9: 3} {
		a := start("12345678m246p56s", 1)
		a.Left = new(left)
		r.update(a)
		var s search
		got := r.current(&s)
		if depth < 3 && (s.limit != 0 || got.Depth != depth || got.Forecast == "") {
			t.Fatal(left, got)
		}
		if depth == 3 && s.limit != depth {
			t.Fatal(left, got, s.limit)
		}
	}
	a := start(waitingHand, 1)
	a.Left = new(5)
	r.update(a)
	r.furiten = true
	// 7 winning copies of 123 unseen tiles, next two draws:
	// 1 - (116/123)*(115/122) rounds to 11%.
	got := r.current(&search{})
	if got.Depth != 2 || got.Forecast != "保持待牌 · 2 摸内自摸约 11%" || !strings.Contains(got.Note, "振听") {
		t.Fatal(got)
	}
}

func TestSimulatedTenpaiKeepsDrawingThroughTheLastTile(t *testing.T) {
	s := search{n: 2, limit: 3}
	p := trajectory{}
	p.left[0], p.left[1], p.left[2] = 1, 1, 1
	p.order[0], p.order[1], p.order[2] = 0, 1, 2
	p.hands[0].waits, p.hands[0].river = 1<<2, 1<<2
	p.hands[1].waits = 1 << 0
	s.advancePath(&p)
	first := p.hands[1]
	if !first.won || p.hands[0].won {
		t.Fatal("wrong first draw")
	}
	s.advancePath(&p)
	if p.hands[0].won {
		t.Fatal("future winning tile leaked")
	}
	s.advancePath(&p)
	if !p.hands[0].won || p.hands[0].utility >= first.utility || p.hands[1] != first {
		t.Fatal("furiten tsumo or win timing", p.hands)
	}
}

func TestInterruptedWallExpansionCannotWriteToNextHand(t *testing.T) {
	defer process([]byte(`{"name":"reset"}`))
	ev := start("19m124568p379s123z", 0)
	ev.Players, ev.Left = 3, new(54)
	data, _ := json.Marshal(ev)
	a := decode(t, process(data))
	for a.Depth < 18 {
		a = nextLayer(t, a.Ticket)
	}
	if a.Samples != sampleBatch || !strings.Contains(a.Forecast, "至流局") {
		t.Fatal(a)
	}
	if pending.step() || pending.cursor != sampleBatch {
		t.Fatal("published partial new batch")
	}
	prev := pending.paths[0]
	b := nextLayer(t, a.Ticket)
	if b.Samples != 2*sampleBatch || b.Depth != 18 || prev != pending.paths[0] {
		t.Fatal("old paths replayed or changed", b)
	}
	pending.step()
	end := decode(t, process([]byte(`{"name":"end"}`)))
	if !end.Idle || resume(a.Ticket, 2*time.Millisecond) != nil || end.Forecast != "" {
		t.Fatal("stale terminal forecast", end)
	}
}
