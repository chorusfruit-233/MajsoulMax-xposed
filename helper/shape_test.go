package main

import (
	"math/rand/v2"
	"os"
	"testing"

	"github.com/EndlessCheng/mahjong-helper/util"
)

// The slow oracle tries every draw independently, including depleted waits.
// It uses the original recursive solver and the separate kokushi formula.
func reference(tiles []int, open int) (int, uint64) {
	distance := func() int {
		n := util.CalculateShanten(tiles)
		if open == 0 {
			n = min(n, orphans(tiles))
		}
		return n
	}
	base := distance()
	var mask uint64
	for t, n := range tiles {
		if n == 4 {
			continue
		}
		tiles[t]++
		if distance() < base {
			mask |= 1 << t
		}
		tiles[t]--
	}
	return base, mask
}

func TestShapeOracle(t *testing.T) {
	rng := rand.New(rand.NewPCG(218, 987))
	cases := 1500
	if os.Getenv("EXTENDED_MAHJONG_TESTS") == "1" {
		cases = 120000
	}
	for i := range cases {
		open := i % 5
		var ts [34]int
		for range 13 - 3*open {
			for {
				tile := rng.IntN(34)
				if i%3 == 0 {
					tile = rng.IntN(9)
				}
				if i%3 == 1 {
					tile = 27 + rng.IntN(7)
				}
				if ts[tile] < 4 {
					ts[tile]++
					break
				}
			}
		}
		h := newHand(ts[:], open)
		got := h.solve()
		n, m := reference(ts[:], open)
		if got.shanten() != n || got.mask() != m {
			t.Fatalf("%d %v: got %d %034b, want %d %034b", i, ts, got.shanten(), got.mask(), n, m)
		}
	}
}
