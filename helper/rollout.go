package main

import (
	"math/bits"
	"math/rand/v2"
)

// One trajectory shares its draws across all competing first discards.
// Only the draw currently being played is visible to the discard policy.
type trajectory struct {
	order  [34 * 4]uint8 // one physical set, never more than the unseen pool
	left   [34]uint8
	played int
	hands  [maxChoices]position
}

type position struct {
	tiles                  [34]uint8
	red                    [3]uint8
	river, waits           uint64
	won                    bool
	shanten, live, utility int
}

func (s *search) startPath(i int, p *trajectory) {
	*p = trajectory{hands: s.initial, left: s.unseen, order: s.deck}
	// A low-discrepancy first index stratifies every power-of-two prefix.
	// Later draws use a seeded partial shuffle without replacement.
	rng := rand.New(rand.NewPCG(0x6155, uint64(i)))
	first := int(uint64(bits.Reverse32(uint32(i))^0x53ca69b1) * uint64(s.total) >> 32)
	for j := 0; j < s.limit; j++ {
		at := first
		if j > 0 {
			at = j + rng.IntN(s.total-j)
		}
		p.order[j], p.order[at] = p.order[at], p.order[j]
	}
}

func (s *search) advancePath(p *trajectory) {
	t := int(p.order[p.played])
	p.left[t]--
	p.played++
	for i := 0; i < s.n; i++ {
		h := &p.hands[i]
		switch {
		case h.won:
			continue
		case h.shanten == 0:
			// Lock the legal waits at tenpai. Furiten still allows tsumo.
			if h.waits&(1<<t) != 0 {
				h.won = true
				h.utility += progressWeight(p.played)
			}
		default:
			h.play(s, t, &p.left, p.played)
		}
	}
}

func liveCopies(mask uint64, left *[34]uint8) (n int) {
	for mask != 0 {
		n += int(left[bits.TrailingZeros64(mask)])
		mask &= mask - 1
	}
	return
}

func (h *position) discard(t int) int {
	h.river |= 1 << t
	h.tiles[t]--
	if t < 27 && t%9 == 4 && h.tiles[t] < h.red[t/9] {
		h.red[t/9]--
		return 1
	}
	return 0
}

// A simulated win must have a yaku. Use a private hand and the simulated
// unseen counts, never mutate the real table or its meld/river slices.
func (h *position) openWaits(s *search, mask uint64, z int, left *[34]uint8) uint64 {
	p := *s.table.p
	var tiles, remaining [34]int
	for t, n := range h.tiles {
		tiles[t] = int(n)
		remaining[t] = int(left[t])
	}
	tiles[z]--
	p.HandTiles34, p.LeftTiles34 = tiles[:], remaining[:]
	return yakuMask(p, mask)
}

// Earlier progress is worth more, independent of the final horizon.
func progressWeight(turn int) int {
	return max(50, 130-3*turn)
}

// For every simulated draw, consider all distinct discards. Factor out
// the three suits unaffected by each discard. The root has already
// enforced the game's one-turn restrictions. Later turns may use those
// tiles again. Keep the chosen wait for all subsequent self-draws.
func (h *position) play(s *search, draw int, left *[34]uint8, turn int) {
	h.tiles[draw]++
	var tiles [34]int
	for t, n := range h.tiles {
		tiles[t] = int(n)
	}
	all := newHand(tiles[:], len(s.table.p.Melds))
	p := all.profiles()
	first := join(&p[0], &p[1], all.melds)
	last := join(&p[2], &p[3], all.melds)
	bestZ, bestDist, bestLive, bestValue := draw, 99, 0, -1
	var bestFuriten bool
	var bestWaits uint64
	for suit := range 4 {
		if all.code[suit] == 0 {
			continue
		}
		other := &last
		if suit >= 2 {
			other = &first
		}
		rest := join(other, &p[suit^1], all.melds)
		for z := 9 * suit; z < min(34, 9*suit+9); z++ {
			if h.tiles[z] == 0 {
				continue
			}
			next := all.remove(z, int(h.tiles[z]))
			path := next.special(shapes.finish(suit, next.code[suit], &rest, all.melds))
			dist := path.shanten()
			if dist > bestDist {
				continue
			}
			mask := path.mask()
			furiten := dist == 0 && mask&(h.river|1<<z) != 0
			if dist == 0 && s.open {
				mask = h.openWaits(s, mask, z, left)
			}
			live := liveCopies(mask, left)
			// On our last draw formal tenpai can still count at an
			// exhaustive draw, even without a yaku or a live winning tile.
			if dist == 0 && live == 0 && turn < s.limit {
				continue
			}
			lost := s.dora[z]
			if z < 27 && z%9 == 4 && h.tiles[z] == h.red[suit] {
				lost++
			}
			value := live * 100 / (10 + lost)
			if furiten {
				value /= 2
			}
			if dist < bestDist || value > bestValue || value == bestValue && s.table.releasePriority(z) > s.table.releasePriority(bestZ) {
				bestZ, bestDist, bestLive, bestValue = z, dist, live, value
				bestFuriten, bestWaits = furiten, mask
			}
		}
	}
	// Earlier improvements count more. Keep part of the value of the
	// resulting wait; a furiten wait still allows a self-draw.
	loss := s.dora[bestZ] + h.discard(bestZ)
	if bestDist == 99 {
		return
	}
	h.utility += (h.shanten-bestDist)*progressWeight(turn) - 7*loss
	if bestDist == 0 {
		h.waits = bestWaits
		bonus := min(50, 5*bestLive)
		if bestFuriten {
			bonus /= 2
		}
		h.utility += bonus
	}
	h.shanten, h.live = bestDist, bestLive
}
