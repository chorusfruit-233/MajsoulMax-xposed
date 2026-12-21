package main

import (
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
