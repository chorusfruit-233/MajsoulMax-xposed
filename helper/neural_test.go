package main

import (
	"encoding/json"
	"math"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestNeuralWeights(t *testing.T) {
	// First held-out sample, including the Python prediction before export.
	x := [featureCount]float32{3, 5, 3, 88, 1, 63, 0.71590906, 20, 16, 0, 0, 1, 0, 0, 9, 1, 0, 2, 24, 4, 4, 2, 2, 0, 0, 16, 0, 77, 0, 3, 4, 0}
	if network == nil {
		t.Fatal("missing embedded model")
	}
	if got := network.predict(x); !(math.Abs(got-1.7198112) < 1e-5) {
		t.Fatal(got)
	}
	bad := slices.Clone(weights)
	bad[500] ^= 1
	for _, data := range [][]byte{nil, weights[:3], weights[1:], bad} {
		if loadNetwork(data) != nil {
			t.Fatal("accepted broken model")
		}
	}
}

func TestNeuralReordersAndFallsBack(t *testing.T) {
	const hand = "5699m149p1s344566z"
	off := practice(hand)
	on := practiceWith(hand, nil, true)
	if off.Neural != "" || off.Heading != "打 四筒" || on.Heading != "打 西风" ||
		on.Metric != off.Metric || on.Neural != "神经网络 · 5 摸预计降 1.01 向听" {
		t.Fatal(off, on)
	}
	saved := network
	defer func() { network = saved }()
	network = nil
	got := practiceWith(hand, nil, true)
	if got.Neural != "模型不可用 · 使用传统算法" {
		t.Fatal(got)
	}
	got.Neural = ""
	if got != off {
		t.Fatal(got, off)
	}
}

func TestNeuralRules(t *testing.T) {
	for _, a := range []action{
		start(waitingHand+"7z", 0),
		start("11223344556677z", 0),
		sanmaOffer("123456p34678s55z4z"),
	} {
		var r round
		want := step(t, &r, a)
		r.neural = true
		got := r.analyze()
		if got.Neural != neuralStatus(0, 0) {
			t.Fatal(got)
		}
		got.Neural = ""
		if want != got {
			t.Fatal(want, got)
		}
	}
	a := start("19m123457p24678s1z", 0)
	a.Players, a.Left = 3, new(6)
	var r round
	r.update(a)
	r.neural = true
	if got := r.analyze(); !strings.Contains(got.Neural, "2 摸预计") {
		t.Fatal(got)
	}
	r.p.LeftDrawTilesCount = 3
	if got := r.analyze(); got.Neural != neuralStatus(0, 0) {
		t.Fatal(got)
	}
	r.p.LeftDrawTilesCount = 45
	r.rivals[1].ready = true
	r.rivals[1].safe[0] = true
	if got := r.analyze(); got.Neural != neuralStatus(0, 0) || got.Defense == "" {
		t.Fatal(got)
	}
	r.rivals[1].ready = false
	r.tsumo = true
	if got := r.analyze(); got.Heading != "可自摸" || got.Neural != neuralStatus(0, 0) {
		t.Fatal(got)
	}
}

func TestNeuralRefresh(t *testing.T) {
	defer func() { pending.reset(); live = round{} }()
	raw, err := json.Marshal(start("12345678m246p568s", 0))
	if err != nil {
		t.Fatal(err)
	}
	consumeMode(raw, true, false)
	p, hand, left := live.p, slices.Clone(live.p.HandTiles34), slices.Clone(live.p.LeftTiles34)
	var previous int64
	for _, on := range []bool{true, false, true} {
		var got advice
		if err := json.Unmarshal(consumeMode([]byte(`{"name":"refresh"}`), false, on), &got); err != nil {
			t.Fatal(err)
		}
		if (got.Neural != "") != on || got.Ticket <= previous || resume(previous, time.Millisecond) != nil {
			t.Fatal(got)
		}
		if p != live.p || !slices.Equal(p.HandTiles34, hand) || !slices.Equal(p.LeftTiles34, left) || live.neural {
			t.Fatal("refresh mutated live table")
		}
		previous = got.Ticket
	}
}

func TestNeuralRetainsAdaptiveSearch(t *testing.T) {
	var plan search
	first := practiceWith("12345678m246p568s", &plan, true)
	if plan.limit < 11 || first.Neural == "" {
		t.Fatal(first)
	}
	for {
		for !plan.step() {
		}
		if got := plan.result(); !strings.Contains(got.Neural, "5 摸预计") || got.Depth != plan.depth {
			t.Fatal(got)
		}
		if plan.depth == plan.limit {
			break
		}
		if !plan.nextLayer() {
			t.Fatal(plan.depth)
		}
	}
}

func BenchmarkNetwork(b *testing.B) {
	r := deals(1)[0]
	c := r.candidates(&danger{}, new([14]candidate))[0]
	for b.Loop() {
		network.predict(r.features(c, 5))
	}
}
