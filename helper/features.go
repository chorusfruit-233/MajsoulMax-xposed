package main

import (
	"math/bits"

	"github.com/EndlessCheng/mahjong-helper/util"
)

// The ordering is part of the embedded network's file format. Statistics
// are shared over suits, so permuting the suits of a four-player hand
// cannot change the prediction. No tile from an opponent's hand is used.
const featureCount = 32

func (r *round) features(c candidate, horizon int) [featureCount]float32 {
	p := r.p
	h := [34]int(p.HandTiles34)
	if c.discard >= 0 {
		h[c.discard]--
	}
	left := p.LeftTiles34
	total := util.CountOfTiles34(left)
	var x [featureCount]float32
	x[0], x[1], x[2] = float32(c.shanten), float32(horizon), float32(r.players)
	x[3], x[4] = float32(total), float32(len(p.Melds))
	x[5], x[6] = float32(c.count), float32(c.count)/float32(max(1, total))
	x[7] = float32(bits.OnesCount64(c.mask))
	x[8] = float32(copies(c.mask&terminals, left))
	if c.shanten <= 3 {
		x[8+c.shanten] = 1
	}
	var suits [3]int
	var river uint64
	for _, t := range p.DiscardTiles {
		river |= 1 << t
	}
	if c.discard >= 0 {
		river |= 1 << c.discard
	}
	x[12] = float32(copies(c.mask&river, left))
	var visible uint64
	value := func(t int) bool { return t >= 31 || t == p.SelfWindTile || t == p.RoundWindTile }
	for _, m := range p.Melds {
		if value(m.Tiles[0]) {
			x[13]++
		}
		for _, t := range m.Tiles {
			visible |= 1 << t
		}
	}
	for t, n := range h {
		if n == 0 {
			continue
		}
		visible |= 1 << t
		x[14]++
		if n >= 2 {
			x[15]++
		}
		if n >= 3 {
			x[16]++
			if value(t) {
				x[13]++
			}
		}
		if n == 2 {
			x[17] += float32(left[t])
		}
		if c.mask>>t&1 != 0 {
			x[18] += float32(left[t])
		}
		if terminals>>t&1 != 0 {
			x[19] += float32(n)
		}
		if t >= 27 {
			x[20] += float32(n)
			if n == 1 {
				x[21]++
			}
			if n == 2 && value(t) {
				x[22] += float32(left[t])
			}
			continue
		}
		suits[t/9] += n
		rank := t % 9
		if rank < 8 && h[t+1] > 0 {
			x[23]++
			if rank > 0 && rank < 7 {
				x[24] += float32(left[t-1] + left[t+2])
			}
		}
		if rank < 7 && h[t+2] > 0 {
			x[25] += float32(left[t+1])
			if h[t+1] > 0 {
				x[26]++
			}
		}
		if n == 1 {
			alone := true
			for z := max(t-2, t-rank); z <= min(t+2, t-rank+8); z++ {
				if z == t {
					continue
				}
				if h[z] > 0 {
					alone = false
				}
				x[27] += float32(left[z])
			}
			if alone {
				x[28]++
			}
		}
	}
	x[29] = float32(max(suits[0], suits[1], suits[2]))
	x[30] = float32(bits.OnesCount64(visible & terminals))
	if p.IsNaki() && visible&terminals == 0 {
		x[31] = 1
	}
	return x
}
