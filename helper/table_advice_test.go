package main

import (
	"slices"
	"strings"
	"testing"
)

func sanmaOffer(hand string) action {
	a := start(hand, 0)
	a.Players, a.Left, a.CanNorth = 3, new(54), true
	return a
}

func TestNorthOfferReplacementAndRiichi(t *testing.T) {
	var r round
	a := sanmaOffer("123456p34678s55z4z")
	got := step(t, &r, a)
	if got.Heading != "建议拔北" || got.Decision != "" || got.Other != "" || r.p.NukiDoraNum != 0 || r.p.HandTiles34[30] != 1 {
		t.Fatal(got)
	}
	step(t, &r, action{Name: "north", Seat: 0})
	if r.canNorth || r.p.NukiDoraNum != 1 || r.p.HandTiles34[30] != 0 || r.nextSeat != 0 {
		t.Fatal(r.p)
	}
	got = step(t, &r, action{Name: "draw", Seat: 0, Tile: "4z", Left: new(53), CanNorth: true})
	if got.Heading != "建议拔北" {
		t.Fatal(got)
	}
	step(t, &r, action{Name: "north", Seat: 0})
	got = step(t, &r, action{Name: "draw", Seat: 0, Tile: "7z", Left: new(52)})
	if !strings.HasPrefix(got.Heading, "打 ") || r.p.NukiDoraNum != 2 || r.p.LeftTiles34[30] != 2 {
		t.Fatal(got)
	}
	step(t, &r, action{Name: "discard", Seat: 0, Tile: "7z", Riichi: true})
	draw := action{Name: "draw", Seat: 0, Tile: "4z", CanNorth: true, Left: new(49)}
	if got := step(t, &r, draw); got.Heading != "建议拔北" {
		t.Fatal(got)
	}
	step(t, &r, action{Name: "north", Seat: 0})
	if got := step(t, &r, action{Name: "draw", Seat: 0, Tile: "1z", Left: new(48)}); got.Heading != "摸切 东风" {
		t.Fatal(got)
	}
}

func TestNorthRespectsOperationAndHand(t *testing.T) {
	var r round
	ordinary := sanmaOffer("123456p34678s55z4z")
	ordinary.CanNorth = false
	four, ended := ordinary, ordinary
	four.Players, four.CanNorth = 4, true
	ended.Left, ended.CanNorth = new(0), true
	for _, a := range []action{ordinary, four, ended, sanmaOffer("19m19p19s1234567z8p"), sanmaOffer("123456p34678s44z7z")} {
		if got := step(t, &r, a); got.Heading == "建议拔北" {
			t.Fatal(a, got)
		}
	}
	win := sanmaOffer("123456p345678s44z")
	win.Tsumo = true
	if got := step(t, &r, win); got.Heading != "可自摸" {
		t.Fatal(got)
	}
}

func TestCallsRequireReachableYaku(t *testing.T) {
	for _, tc := range []struct{ hand, tile, combination, want string }{
		{"23m345p466s5578p7s", "1m", "2m|3m", "建议跳过 · 无法断幺九"},
		{"23m23567p224468s", "1m", "2m|3m", "建议跳过"},
		{"34m345p67s2246p7s8p", "2m", "3m|4m", "用三万四万吃"},
		{"66z123p345s47p23s1m", "6z", "6z|6z", "碰 发财"},
	} {
		var r round
		step(t, &r, start(tc.hand, 1))
		before := slices.Clone(r.p.HandTiles34)
		got := step(t, &r, action{Name: "discard", Seat: 0, Tile: tc.tile, Calls: []string{tc.combination}})
		if !strings.Contains(got.Other, tc.want) || !slices.Equal(before, r.p.HandTiles34) || len(r.p.Melds) != 0 {
			t.Fatalf("%s %+v", tc.hand, got)
		}
		if !strings.Contains(tc.want, "跳过") && !strings.Contains(got.Other, "有役进张") {
			t.Fatal(got)
		}
	}
}

func TestCallConservesTilesAndRespectsExhaustedRoutes(t *testing.T) {
	var r round
	step(t, &r, start("66z123p345s47p23s1m", 1))
	r.update(action{Name: "discard", Seat: 0, Tile: "6z", Calls: []string{"6z|6z"}})
	tmp, name := r.tryCall("6z|6z")
	if name == "" {
		t.Fatal("missing pon")
	}
	d := danger{}
	c := tmp.candidates(&d, new([14]candidate))[0]
	if c.path == "" || c.shanten != 1 {
		t.Fatal(c)
	}
	before := tmp.analysisCopy()
	if path := tmp.openPath(&c); path == "" || !slices.Equal(before.p.HandTiles34, tmp.p.HandTiles34) || !slices.Equal(before.p.LeftTiles34, tmp.p.LeftTiles34) {
		t.Fatal(path)
	}
	clear(tmp.p.LeftTiles34)
	if path := tmp.openPath(&c); path != "" {
		t.Fatal(path)
	}
}
