package main

import (
	"math/rand/v2"
	"testing"

	"github.com/EndlessCheng/mahjong-helper/util"
)

var benchResult advice

// Reproducible mix of different deals, not repeated analysis of one hand.
func deals(n int) []round {
	rng := rand.New(rand.NewPCG(114, 514))
	rounds := make([]round, n)
	for i := range rounds {
		deck := rng.Perm(136)
		a := start("", 0)
		for _, v := range deck[:14] {
			a.Tiles = append(a.Tiles, util.Mahjong[v/4])
		}
		if !rounds[i].start(a) {
			panic(a)
		}
	}
	return rounds
}

func BenchmarkDeals(b *testing.B) {
	rs := deals(1024)
	i := 0
	for b.Loop() {
		benchResult = rs[i].analyze()
		i = (i + 1) % len(rs)
	}
}

func BenchmarkTenpai(b *testing.B) {
	for b.Loop() {
		benchResult = practice(waitingHand + "7z")
	}
}

func BenchmarkFlush(b *testing.B) {
	for b.Loop() {
		benchResult = practice("11223345678899m")
	}
}

func BenchmarkCall(b *testing.B) {
	var r round
	r.apply(start("66z456p678s55z34m7z", 1))
	r.apply(action{Name: "discard", Seat: 0, Tile: "6z", Calls: []string{"6z|6z"}})
	for b.Loop() {
		benchResult = r.analyze()
	}
}

func BenchmarkOneAway(b *testing.B) {
	for b.Loop() {
		benchResult = practice("123m345p67s5566z89m")
	}
}
