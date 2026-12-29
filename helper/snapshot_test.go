package main

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/EndlessCheng/mahjong-helper/util"
	"github.com/EndlessCheng/mahjong-helper/util/model"
)

func eastThree() action {
	// Ten concealed tiles and a pon in East 3 with ten live tiles left.
	hand := start("123347m68p55s", 0)
	hand.Name, hand.Dealer, hand.Seat, hand.Left = "", 2, 3, new(10)
	hand.Doras = []string{"8p"}
	return action{Name: "restore", Snapshot: &tableSnapshot{hand, []seatSnapshot{
		{River: []string{"1z", "6z", "6z", "2z"}, Melds: []action{
			{Mode: 1, Tiles: []string{"3s", "3s", "3s"}, Froms: []int{0, 2, 0}},
		}},
		{River: []string{"4s", "4z", "5z"}, Riichi: true},
		{River: []string{"1p", "2p"}},
		{River: []string{"9s"}},
	}}}
}

func TestReenterWithOpenHandThenContinue(t *testing.T) {
	var r round
	r.update(action{Name: "sync"})
	a := eastThree()
	raw, _ := json.Marshal(a)
	var decoded action
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatal(err)
	}
	got := step(t, &r, decoded)
	t.Logf("after reentry: %+v", got)
	if got.Context != "东三局" || r.me != 0 || r.p.IsParent || !r.p.IsNaki() ||
		r.p.LeftDrawTilesCount != 10 || r.remainingDraws() != 3 || len(r.p.DiscardTiles) != 4 ||
		util.CountOfTiles34(r.p.HandTiles34) != 10 || r.p.LeftTiles34[20] != 1 ||
		r.p.LeftTiles34[16] != 2 || !r.rivals[1].ready || !r.rivals[2].safe[20] {
		t.Fatal(r, r.p, got)
	}
	draw := action{Name: "draw", Seat: 0, Tile: "7p", Left: new(9), Step: 121}
	next := step(t, &r, draw)
	t.Logf("after drawing: %+v", next)
	if !strings.HasPrefix(next.Heading, "打 ") || next.Decision != "" || step(t, &r, draw) != next {
		t.Fatal(next)
	}
	discard := action{Name: "discard", Seat: 0, Tile: "7m", Step: 122}
	after := step(t, &r, discard)
	if step(t, &r, discard) != after || step(t, &r, draw) != after || len(r.p.DiscardTiles) != 5 {
		t.Fatal(r.p)
	}
	// Retries with no header can still be identified by an identical wall count.
	draw.Step, draw.Left, draw.Tile = 0, new(5), "9p"
	step(t, &r, draw)
	step(t, &r, draw)
	if r.p.HandTiles34[17] != 1 {
		t.Fatal(r.p)
	}
}

func TestRestoreHistoryAndIncrementalSync(t *testing.T) {
	var r round
	a := eastThree()
	a.Snapshot.Self = nil // only one player has a meld
	a.Actions = []action{
		{Name: "draw", Seat: 3, Left: new(10), Step: 119},
		{Name: "discard", Seat: 3, Tile: "9s", Step: 120},
		{Name: "draw", Seat: 0, Tile: "7p", Left: new(9), Step: 121},
	}
	step(t, &r, a)
	if r.me != 0 || r.p.LeftTiles34[26] != 3 || r.p.LeftDrawTilesCount != 9 || r.p.HandTiles34[15] != 1 {
		t.Fatal(r.p)
	}
	if got := r.receive(action{Name: "recovering"}); !got.Idle || got.Waits != "" {
		t.Fatal(got)
	}
	step(t, &r, action{Name: "restore", Actions: []action{a.Actions[2], {Name: "discard", Seat: 0, Tile: "7m", Step: 122}}})
	if r.p.HandTiles34[6] != 0 || r.step != 122 {
		t.Fatal(r.p, r.step)
	}
	if got := r.receive(action{Name: "restore", Actions: []action{{Name: "draw", Seat: 1, Step: 124}}}); !got.Idle || r.p != nil {
		t.Fatal(got)
	}
	// A truncated replay must not override a newer, usable snapshot.
	a.Actions = []action{start(waitingHand, 1)}
	step(t, &r, a)
	if r.p.LeftDrawTilesCount != 10 || r.me != 0 {
		t.Fatal(r.p)
	}
}

func TestRestoredRedPonKanAndNorth(t *testing.T) {
	var r round
	hand := start("19m123p67s11z4z", 1)
	hand.Left, hand.Seat = new(2), 0
	a := action{Name: "restore", Snapshot: &tableSnapshot{hand, []seatSnapshot{
		{River: []string{"0p"}, Melds: []action{{Mode: 3, Tiles: []string{"9s", "9s", "9s", "9s"}}}},
		{Melds: []action{{Mode: 1, Tiles: []string{"5p", "0p", "5p"}, Froms: []int{1, 0, 1}}, {Tiles: []string{"4z"}}}},
		{},
	}}}
	// Fourth five is visible in hand, so a retained called discard must
	// not be subtracted a second time.
	a.Snapshot.Tiles[0] = "5p"
	step(t, &r, a)
	if r.players != 3 || r.p.NukiDoraNum != 1 || r.p.NumRedFives[1] != 1 || r.red[1] != 0 || r.p.LeftTiles34[26] != 0 {
		t.Fatal(r.p)
	}
	step(t, &r, action{Name: "draw", Seat: 1, Tile: "6p", Left: new(1)})
	step(t, &r, action{Name: "kan", Seat: 1, Tile: "5p", Mode: 2})
	if r.p.Melds[0].MeldType != model.MeldTypeKakan || r.p.LeftTiles34[13] != 0 {
		t.Fatal(r.p)
	}
}

func TestSnapshotRejectsInvalidStateAndRecovers(t *testing.T) {
	var r round
	for _, corrupt := range []func(*tableSnapshot){
		func(s *tableSnapshot) { s.Tiles = s.Tiles[:9] },
		func(s *tableSnapshot) { s.Self = new(3) },
		func(s *tableSnapshot) { s.Table[0].Melds[0].Tiles[0] = "7z" },
		func(s *tableSnapshot) { s.Table[0].Melds[0].Froms[1] = 5 },
		func(s *tableSnapshot) { s.Table[1].River = []string{"2z", "2z", "2z", "2z"} },
		func(s *tableSnapshot) { s.Table = nil },
		func(s *tableSnapshot) { s.Left = nil },
	} {
		step(t, &r, eastThree())
		a := eastThree()
		corrupt(a.Snapshot)
		if got := r.receive(a); got != outOfSync || r.p != nil {
			t.Fatal(a.Snapshot, got)
		}
	}
	step(t, &r, eastThree())
	sim := r.analysisCopy()
	sim.p.HandTiles34[0]--
	sim.p.LeftTiles34[0]--
	sim.p.DiscardTiles[0] = 0
	if r.p.HandTiles34[0] != 1 || r.p.LeftTiles34[0] != 3 || r.p.DiscardTiles[0] != 27 {
		t.Fatal(r.p)
	}
}

func TestSnapshotTailDoesNotRepeatPonOrNorth(t *testing.T) {
	var r round
	a := eastThree()
	pon := a.Snapshot.Table[0].Melds[0]
	pon.Name, pon.Seat, pon.Step = "meld", 0, 120
	a.Actions = []action{pon, {Name: "draw", Step: 121, Seat: 0, Tile: "7p", Left: new(9)}}
	r.update(a)
	if r.p == nil || len(r.p.Melds) != 1 || r.step != 121 {
		t.Fatal(r.p, r.step)
	}
	b := start("123456p34678s55z", 0)
	b.Left = new(53)
	s := &tableSnapshot{b, make([]seatSnapshot, 3)}
	s.Table[0].Melds = []action{{Tiles: []string{"4z"}}}
	r.update(action{Name: "restore", Snapshot: s, Actions: []action{
		{Name: "north", Seat: 0, Step: 17},
		{Name: "draw", Seat: 0, Tile: "7z", Left: new(52), Step: 18},
	}})
	if r.p == nil || r.p.NukiDoraNum != 1 || r.p.LeftTiles34[30] != 3 || r.drawn != "7z" {
		t.Fatal(r.p)
	}
}
