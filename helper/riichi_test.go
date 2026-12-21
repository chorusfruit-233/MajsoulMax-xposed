package main

import (
	"slices"
	"strings"
	"testing"
)

func TestRiichiOrDama(t *testing.T) {
	for _, test := range []struct{ hand, decision, reason, note string }{
		{waitingHand + "7z", "建议立直", "暗听无役", "立直估点  2000 点"},
		{waitingHand, "建议立直", "暗听无役", "2000 点"},
		{"12334m456p678s33p7z", "建议立直", "待牌充足", "暗听 1500  ·  立直 2900"},
		{"113355m2244p66s5z7z", "建议立直", "打点低", "暗听 2400  ·  立直 4800"},
		{"456p678s55z34m7z#1111M", "建议立直", "暗听无役", "立直估点"},
		{"11233456789m333p", "建议立直", "部分", "暗听可荣和  三万×2"},
		{"1122334455667m7z", "建议暗听", "满贯", "暗听 22300  ·  立直 29100"},
		{"19m19s19p1234567z2m", "建议暗听", "国士无双", "国士无双"},
	} {
		a := practice(test.hand)
		if a.Decision != test.decision || !strings.Contains(a.Reason, test.reason) || !strings.Contains(a.Note, test.note) {
			t.Errorf("%s: %+v", test.hand, a)
		}
	}
	a := practice("11233456789m333p")
	if a.Counts != "3 种 · 8 枚" || a.Waits != "三万×2  六万×3  九万×3" {
		t.Fatal("lost tsumo or riichi waits", a)
	}
	for _, h := range []string{"456p678s55z34m7z#123m", "12345678m246p568s", waitingHand + "5m", "123m"} {
		if a := practice(h); a.Decision != "" || a.Reason != "" {
			t.Errorf("unexpected declaration on %s: %+v", h, a)
		}
	}
}

func TestRiichiPermissionAndLifetime(t *testing.T) {
	var r round
	opening := start(waitingHand, 1)
	opening.Doras = []string{"4p"}
	if a := step(t, &r, opening); a.Decision != "" || !strings.Contains(a.Note, "无役") {
		t.Fatal("off turn or dora counted as a yaku", a)
	}
	draw := action{Name: "draw", Seat: 1, Tile: "7z", Left: new(40), RiichiTiles: []string{"7z"}}
	got := step(t, &r, draw)
	if got.Decision != "建议立直" || got.Note != "立直估点  2600 点" {
		t.Fatal(got)
	}
	if restored := step(t, &r, action{Name: "restore", Actions: []action{opening, draw}}); restored != got {
		t.Fatal(restored)
	}
	for _, test := range []struct {
		change func(*action, *action)
		want   string
	}{
		{func(a, b *action) { a.LowScore = true }, "1000"},
		{func(a, b *action) { b.Left = new(3) }, "余牌不足"},
		{func(a, b *action) { b.RiichiTiles = []string{"1m"} }, "这张牌"},
		{func(a, b *action) { b.NoRiichi, b.RiichiTiles = true, nil }, "本巡"},
	} {
		start, event := opening, draw
		test.change(&start, &event)
		a := step(t, &r, action{Name: "restore", Actions: []action{start, event}})
		if a.Decision != "建议暗听" || !strings.Contains(a.Reason, test.want) || !strings.Contains(a.Note, "仅可自摸") {
			t.Errorf("%s: %+v", test.want, a)
		}
	}
	if a := step(t, &r, action{Name: "discard", Seat: 1, Tile: "7z"}); a.Decision != "" || a.Reason != "" {
		t.Fatal("stale declaration", a)
	}
	draw.RiichiTiles, draw.Left = nil, new(4)
	if a := step(t, &r, draw); a.Decision != "建议立直" {
		t.Fatal("previous restrictions leaked or incorrect wall boundary", a)
	}
	step(t, &r, action{Name: "discard", Seat: 1, Tile: "7z", Riichi: true})
	if a := step(t, &r, draw); a.Decision != "" || a.Heading != "摸切 红中" {
		t.Fatal("already declared", a)
	}
	draw.Tsumo = true
	if a := step(t, &r, action{Name: "restore", Actions: []action{opening, draw}}); a.Decision != "" || a.Heading != "可自摸" {
		t.Fatal(a)
	}
}

func TestRiichiWaitQualityAndDefense(t *testing.T) {
	var r round
	a := start("12334m456p678s33p7z", 0)
	step(t, &r, a)
	r.rivals[1].ready, r.rivals[2].ready = true, true
	if got := r.analyze(); got.Decision != "建议暗听" || !strings.Contains(got.Reason, "多家") || got.Defense == "" {
		t.Fatal(got)
	}
	a.Left = new(8)
	if got := step(t, &r, a); got.Decision != "建议暗听" || !strings.Contains(got.Reason, "临近流局") {
		t.Fatal(got)
	}
	step(t, &r, start(waitingHand+"7z", 0))
	r.p.LeftTiles34[1], r.p.LeftTiles34[4] = 0, 1
	if got := r.analyze(); got.Decision != "建议暗听" || !strings.Contains(got.Note, "仅可自摸") {
		t.Fatal(got)
	}
	r.p.LeftTiles34[4] = 0
	if got := r.analyze(); got.Decision != "" {
		t.Fatal("exhausted wait", got)
	}
	r.p.LeftTiles34[4] = 4
	r.p.DiscardTiles = []int{1}
	if got := r.analyze(); got.Decision != "建议暗听" || !strings.Contains(got.Note, "振听") {
		t.Fatal(got)
	}
}

func TestRiichiRedAndSanma(t *testing.T) {
	var r round
	a := start("12334m123p789s55z0s", 0)
	a.RiichiTiles = []string{"0s"}
	if got := step(t, &r, a); got.Decision != "建议立直" || got.Heading != "打 赤五索" {
		t.Fatal(got)
	}
	a.RiichiTiles = []string{"5s"}
	if got := step(t, &r, a); got.Decision != "建议暗听" || !strings.Contains(got.Reason, "这张牌") {
		t.Fatal("red five permission", got)
	}
	a = start("123p456s678s55z34p7z", 0)
	a.Players = 3
	got := step(t, &r, a)
	if got.Decision != "建议立直" || got.Note != "" || !strings.Contains(got.Context, "三麻") {
		t.Fatal(got)
	}
	step(t, &r, start("12334m406p678s55z7z", 0))
	h, reds, left := slices.Clone(r.p.HandTiles34), slices.Clone(r.p.NumRedFives), slices.Clone(r.p.LeftTiles34)
	first := r.analyze()
	if first != r.analyze() || !slices.Equal(h, r.p.HandTiles34) || !slices.Equal(reds, r.p.NumRedFives) ||
		!slices.Equal(left, r.p.LeftTiles34) || r.p.IsRiichi || r.p.IsTsumo || len(r.p.DiscardTiles) != 0 {
		t.Fatal("scoring altered the live hand", first)
	}
}
