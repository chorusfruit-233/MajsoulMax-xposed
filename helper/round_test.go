package main

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"

	"github.com/EndlessCheng/mahjong-helper/util"
	"github.com/EndlessCheng/mahjong-helper/util/model"
)

func start(hand string, seat int) action {
	a := action{Name: "start", Self: &seat, Players: 4, Left: new(69)}
	var group string
	for _, ch := range hand {
		if ch >= '0' && ch <= '9' {
			group += string(ch)
			continue
		}
		for _, n := range group {
			a.Tiles = append(a.Tiles, string([]rune{n, ch}))
		}
		group = ""
	}
	return a
}

func step(t *testing.T, r *round, a action) advice {
	t.Helper()
	result := r.receive(a)
	if r.p == nil || result.Idle || result.Invalid {
		t.Fatalf("lost hand after %+v: %+v", a, result)
	}
	return result
}

const waitingHand = "123m456p678s55z34m"

func TestPractice(t *testing.T) {
	a := practice(waitingHand + "7z")
	t.Logf("preview: %+v", a)
	if a.Heading != "打 红中" || a.Metric != "听牌" || a.Counts != "2 种 · 7 枚" || a.Waits != "二万×3  五万×4" || !strings.HasPrefix(a.Note, "立直估点") {
		t.Fatal(a)
	}
	for _, hand := range []string{"", "123m", "11111m123p123s55z", "123m456p678s55z34m8z", "0123456789m1234x", "123m456p678s55z34m#", "123p678s55z34m#126m", "123m 123p 123s 44z + 5m", "123m 123p 123s 00z 12s"} {
		if !practice(hand).Invalid {
			t.Errorf("invalid input accepted %s", hand)
		}
	}
	for _, hand := range []string{"123m 406p 678s 55z 34m", "456p678s55z34m#123m", "456p678s55z34m#1111M", "1122334455667z", "19m19s19p1234567z"} {
		if got := practice(hand); got.Heading != "听牌" {
			t.Errorf("%s: %+v", hand, got)
		}
	}
	for _, hand := range []string{"123m456p678s55z345m", "11223344556677z", "19m19p19s11234567z"} {
		if a := practice(hand); a.Heading != "和牌形" {
			t.Errorf("%s: %+v", hand, a)
		}
	}
}

func TestVisibleTilesRiichiAndRoundBoundary(t *testing.T) {
	var r round
	a := start(waitingHand, 1)
	a.Doras = []string{"2m"}
	if got := step(t, &r, a); got.Counts != "2 种 · 6 枚" {
		t.Fatal(got)
	}
	draw := action{Name: "draw", Seat: 0, Tile: "5m", Doras: []string{"2m"}}
	if got := step(t, &r, draw); got.Counts != "2 种 · 6 枚" {
		t.Fatal(got)
	}
	got := step(t, &r, action{Name: "discard", Seat: 0, Tile: "2m", Riichi: true})
	if !strings.Contains(got.Defense, "现物 二万") || got.Counts != "2 种 · 5 枚" {
		t.Fatal(got)
	}
	got = step(t, &r, action{Name: "draw", Seat: 1, Tile: "7z", Left: new(66)})
	if got.Heading != "打 红中" || got.Metric != "听牌" || got.Defense == "" {
		t.Fatal(got)
	}
	got = step(t, &r, action{Name: "discard", Seat: 1, Tile: "7z", Riichi: true})
	if got.Heading != "已立直" || got.Defense != "" {
		t.Fatal(got)
	}
	got = step(t, &r, action{Name: "draw", Seat: 1, Tile: "0p"})
	if got.Heading != "摸切 赤五筒" {
		t.Fatal(got)
	}
	got = step(t, &r, action{Name: "discard", Seat: 1, Tile: "0p"})
	if r.red[1] != 0 || r.p.NumRedFives[1] != 0 {
		t.Fatal(got)
	}
	got = step(t, &r, action{Name: "discard", Seat: 2, Tile: "5m", Ron: true})
	if got.Heading != "可荣和" {
		t.Fatal(got)
	}
	if got = r.receive(action{Name: "end"}); !got.Idle || r.p != nil || got.Waits != "" {
		t.Fatal(got)
	}
	if got = step(t, &r, start(waitingHand+"7z", 0)); got.Defense != "" || got.Counts != "2 种 · 7 枚" {
		t.Fatal(got)
	}
}

func TestChiForbiddenAndFuriten(t *testing.T) {
	var r round
	step(t, &r, start("23m456p678s55z34m7z", 1))
	step(t, &r, action{Name: "discard", Seat: 0, Tile: "1m"})
	a := action{Name: "meld", Seat: 1, Mode: 0, Tiles: []string{"2m", "3m", "1m"}, Froms: []int{1, 1, 0}, Forbidden: []string{"7z"}}
	got := step(t, &r, a)
	if got.Heading == "打 红中" || !slices.Equal(r.p.Melds[0].Tiles, []int{0, 1, 2}) || r.p.LeftTiles34[0] != 3 {
		t.Fatal(got)
	}
	got = step(t, &r, action{Name: "discard", Seat: 1, Tile: "7z", Furiten: true})
	if !strings.Contains(got.Note, "振听") {
		t.Fatal(got)
	}
}

func TestMeldAndKanBookkeeping(t *testing.T) {
	var r round
	step(t, &r, start("55m456p678s55z34m7z", 1))
	step(t, &r, action{Name: "discard", Seat: 0, Tile: "0m"})
	step(t, &r, action{Name: "meld", Seat: 1, Mode: 1, Tiles: []string{"5m", "5m", "0m"}, Froms: []int{1, 1, 0}})
	if r.p.NumRedFives[0] != 1 || r.red[0] != 0 || r.p.LeftTiles34[4] != 1 {
		t.Fatal(r.p)
	}
	step(t, &r, action{Name: "discard", Seat: 1, Tile: "7z"})
	step(t, &r, action{Name: "draw", Seat: 1, Tile: "5m"})
	step(t, &r, action{Name: "kan", Seat: 1, Mode: 2, Tile: "5m"})
	if len(r.p.Melds) != 1 || r.p.Melds[0].MeldType != model.MeldTypeKakan || r.p.LeftTiles34[4] != 0 {
		t.Fatal(r.p)
	}

	step(t, &r, start("0555m123p123s55z67s", 0))
	step(t, &r, action{Name: "kan", Seat: 0, Mode: 3, Tile: "5m", Doras: []string{"7z", "6z"}})
	if r.p.IsNaki() || r.p.CountDora() != 3 || r.red[0] != 0 || len(r.p.DoraTiles) != 2 {
		t.Fatal(r.p)
	}
	step(t, &r, action{Name: "draw", Seat: 0, Tile: "5s", Tsumo: true})

	step(t, &r, start("555m456p678s55z34m", 1))
	step(t, &r, action{Name: "discard", Seat: 0, Tile: "0m"})
	step(t, &r, action{Name: "meld", Seat: 1, Mode: 2, Tiles: []string{"5m", "5m", "5m", "0m"}, Froms: []int{1, 1, 1, 0}})
	if !r.p.IsNaki() || r.p.LeftTiles34[4] != 0 || r.p.NumRedFives[0] != 1 {
		t.Fatal(r.p)
	}
}

func TestOpponentCallsAndSanma(t *testing.T) {
	var r round
	step(t, &r, start(waitingHand, 1))
	step(t, &r, action{Name: "discard", Seat: 0, Tile: "0m"})
	step(t, &r, action{Name: "meld", Seat: 2, Mode: 1, Tiles: []string{"5m", "5m", "0m"}, Froms: []int{2, 2, 0}})
	if r.p.LeftTiles34[4] != 1 {
		t.Fatal(r.p)
	}
	step(t, &r, action{Name: "kan", Seat: 2, Mode: 2, Tile: "5m"})
	step(t, &r, action{Name: "kan", Seat: 2, Mode: 3, Tile: "1s"})
	if r.p.LeftTiles34[4] != 0 || r.p.LeftTiles34[18] != 0 {
		t.Fatal(r.p)
	}
	a := start("19m123p678s55z34p4z", 2)
	a.Players = 3
	a.Doras = []string{"1m"}
	got := step(t, &r, a)
	if r.p.LeftTiles34[1] != 0 || r.p.DoraTiles[0] != 8 || !strings.Contains(got.Context, "三麻") {
		t.Fatal(got)
	}
	step(t, &r, action{Name: "draw", Seat: 2, Tile: "4z"})
	step(t, &r, action{Name: "north", Seat: 2})
	step(t, &r, action{Name: "north", Seat: 1})
	if r.p.NukiDoraNum != 1 || r.p.LeftTiles34[30] != 1 {
		t.Fatal(r.p)
	}
}

func TestRecoverAfterMissingData(t *testing.T) {
	var r round
	a := start(waitingHand, 1)
	a.Self = nil
	step(t, &r, a)
	b := action{Name: "draw", Seat: 1, Tile: "7z"}
	got := step(t, &r, b)
	if r.me != 1 || got.Heading != "打 红中" {
		t.Fatal(got)
	}
	for _, bad := range []action{b, {Name: "discard", Seat: 1, Tile: "9s"}, {Name: "discard", Seat: 6, Tile: "2m"}, {Name: "draw", Seat: 1, Tile: "1x"}, {Name: "sync"}, {Name: "restore"}} {
		if after := r.receive(bad); !after.Idle || r.p != nil || after.Waits != "" {
			t.Fatal(bad, after)
		}
		if after := step(t, &r, action{Name: "restore", Actions: []action{a, b}}); after != got {
			t.Fatal(after)
		}
	}
	if got := r.receive(action{Name: "unsupported"}); !got.Idle || got.Heading != "特殊玩法" {
		t.Fatal(got)
	}
}

func TestPracticeIsIsolatedAndMalformedFeedClearsLiveHand(t *testing.T) {
	request, _ := json.Marshal(start(waitingHand, 1))
	process(request)
	process([]byte(`{"name":"practice","hand":"123m456p789s555z11p"}`))
	if live.p == nil || util.CountOfTiles34(live.p.HandTiles34) != 13 {
		t.Fatal("preview mutated live hand")
	}
	output := process([]byte("{"))
	if live.p != nil || !json.Valid(output) || !strings.Contains(string(output), "重新同步") {
		t.Fatal(string(output))
	}
}

func BenchmarkBusyTurn(b *testing.B) {
	for b.Loop() {
		practice("12345678m246p568s")
	}
}

func TestLegalMeldHintDoesNotChangeHand(t *testing.T) {
	var r round
	step(t, &r, start("66z456p678s55z34m7z", 1))
	before := slices.Clone(r.p.HandTiles34)
	got := step(t, &r, action{Name: "discard", Seat: 0, Tile: "6z", Calls: []string{"6z|6z"}})
	if !strings.Contains(got.Other, "碰 发") || !strings.Contains(got.Other, "听牌") || !slices.Equal(r.p.HandTiles34, before) || len(r.p.Melds) != 0 {
		t.Fatal(got)
	}
	if after := step(t, &r, action{Name: "draw", Seat: 1, Tile: "1m"}); strings.Contains(after.Other, "碰") {
		t.Fatal(after)
	}
}

func TestLongWaitsKeepIndividualTileNames(t *testing.T) {
	left := make([]int, 34)
	left[0], left[1], left[9], left[18], left[33] = 1, 2, 2, 2, 1
	if got, n := waitNames(1|1<<1|1<<4|1<<9|1<<18|1<<33, left); n != 5 || got != "一万 二万 一筒 一索 红中" {
		t.Fatalf("unexpected tiles: %q", got)
	}
}
