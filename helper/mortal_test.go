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

func TestMortalRequiresFullHistory(t *testing.T) {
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
		t.Fatal("sanma missing scores or indicator")
	}
}

func TestSanmaPolicyReplayAndLegalActions(t *testing.T) {
	a := sanmaOffer("123406p34678s55z4z")
	a.Doras, a.Scores = []string{"9m"}, []int{35000, 35000, 35000}
	a.CanKan, a.CanAbort = true, true
	var r round
	r.update(a)
	m := r.mortalInput()
	if m == nil || m.Players != 3 || len(m.Labels) != 44 || m.Labels[38] != "拔北" ||
		m.Labels[40] != "杠" || m.Labels[42] != "九种九牌" || m.Labels[35] != "打 赤五筒" ||
		m.Labels[13] != "" || !strings.Contains(m.Replay, "5pr") {
		t.Fatal(m)
	}
	r.canNorth = false
	if r.mortalInput().Labels[38] != "" {
		t.Fatal("no offer")
	}
	r.update(action{Name: "north", Seat: 0})
	if r.mortalInput() != nil {
		t.Fatal("wait for replacement")
	}
	r.update(action{Name: "draw", Seat: 0, Tile: "2z"})
	r.update(action{Name: "discard", Seat: 0, Tile: "2z", Tsumogiri: true})
	r.update(action{Name: "draw", Seat: 1})
	r.update(action{Name: "north", Seat: 1})
	r.update(action{Name: "draw", Seat: 1, Tile: "1m"})
	r.update(action{Name: "discard", Seat: 1, Tile: "5z", Calls: []string{"5z|5z"}})
	m = r.mortalInput()
	if m == nil || m.Labels[38] != "" || !strings.Contains(m.Labels[39], "碰") || m.Labels[43] != "跳过" ||
		strings.Count(m.Replay, "nukidora") != 2 || strings.Contains(m.Replay, "1m") {
		t.Fatal(m)
	}
}

func TestSanmaPractice(t *testing.T) {
	for _, invalid := range []string{"12334m456p678s557z", "123456p34678s55z4z#123s", "123456p34678s#123s", "123456p34678s#333m", "123400p34678s55z4z"} {
		if !practiceFor(invalid, &search{}, true, 3).Invalid {
			t.Fatalf("accepted %s", invalid)
		}
	}
	a := practiceFor("123456p34678s55z4z", &search{}, true, 3)
	if a.Mortal == nil || a.Mortal.Players != 3 || a.Mortal.Labels[38] != "拔北" ||
		!strings.Contains(a.Mortal.Replay, "[35000,35000,35000]") || a.Heading != "建议拔北" {
		t.Fatal(a)
	}
}
