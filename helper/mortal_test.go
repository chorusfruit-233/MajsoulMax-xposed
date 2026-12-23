package main

import (
	"reflect"
	"strings"
	"testing"
)

func TestMortalOmitsPrivateDrawsAndDeduplicatesRiichi(t *testing.T) {
	var r round
	a := start("23m044p234678s56z", 1)
	a.Doras = []string{"4z"}
	a.Scores = []int{21000, 26000, 24000, 29000}
	a.Step = 1
	r.update(a)
	if r.p == nil || r.mortalInput() != nil {
		t.Fatal("unexpected opening")
	}
	r.update(action{Name: "discard", Seat: 0, Tile: "1m", Calls: []string{"2m|3m"}, Step: 2})
	m := r.mortalInput()
	if m == nil || m.Labels[38] != "用二万三万吃" || !strings.Contains(m.Replay, "5pr") || !strings.Contains(m.Replay, `"dora_marker":"N"`) {
		t.Fatal(m)
	}
	actions := []action{
		{Name: "meld", Seat: 1, Mode: 0, Tiles: []string{"2m", "3m", "1m"}, Froms: []int{1, 1, 0}, Step: 3},
		{Name: "discard", Seat: 1, Tile: "6z", Step: 4},
		{Name: "draw", Seat: 2, Tile: "9s", Step: 5},
		{Name: "discard", Seat: 2, Tile: "7z", Riichi: true, Tsumogiri: true, Step: 6},
		{Name: "reach", Seat: 2, Step: 7},
		{Name: "draw", Seat: 3, Reach: new(2), Step: 8},
	}
	for _, v := range actions {
		r.update(v)
		r.update(v)
	}
	if r.p == nil || len(r.history) != 8 || r.history[4].Tile != "" {
		t.Fatal("lost or exposed draw")
	}
	events := r.replay()
	if len(events) != 10 || events[3]["type"] != "chi" || !reflect.DeepEqual(events[3]["consumed"], []string{"2m", "3m"}) ||
		events[5]["pai"] != "?" || events[6]["type"] != "reach" || events[7]["tsumogiri"] != true || events[8]["type"] != "reach_accepted" || events[9]["type"] != "tsumo" {
		t.Fatal(events)
	}
	r.update(action{Name: "end"})
	if r.history != nil {
		t.Fatal("history survived round")
	}
}

func TestMortalRequiresFullFourPlayerHistory(t *testing.T) {
	a := start("12334m456p678s557z", 0)
	a.Doras = []string{"3s"}
	var r round
	r.update(a)
	if r.mortalInput() != nil {
		t.Fatal("scores missing")
	}
	a.Scores = []int{25000, 25000, 25000, 25000}
	a.RiichiTiles = []string{"7z"}
	r.update(a)
	m := r.mortalInput()
	if m == nil || m.Labels[37] != "立直" || !m.Reach[33] || m.Reach[0] || m.Labels[33] != "打 红中" {
		t.Fatal(m)
	}
	r.update(sanmaOffer("123456p34678s55z4z"))
	if r.mortalInput() != nil {
		t.Fatal("sanma routed to four-player model")
	}
}
