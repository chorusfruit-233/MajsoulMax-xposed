package main

import (
	"fmt"
	"math/bits"
	"slices"
	"strings"
	"time"

	"github.com/EndlessCheng/mahjong-helper/util/model"
)

// Simulate only exact pairs offered by the game. The claimed tile was
// already exposed. Copy all mutable slices used by the simulation.
func (r *round) tryCall(choice string) (round, string) {
	left, right, ok := strings.Cut(choice, "|")
	if !ok || len(r.p.Melds) >= 4 {
		return round{}, ""
	}
	a, ra := tile(left)
	b, rb := tile(right)
	called, red := tile(r.offered)
	if min(a, b, called) < 0 {
		return round{}, ""
	}
	m := model.Meld{Tiles: []int{a, b, called}, SelfTiles: []int{a, b}, CalledTile: called, ContainRedFive: ra || rb || red, RedFiveFromOthers: red}
	slices.Sort(m.Tiles)
	chi := a != b
	if !validMeld(m.Tiles, chi) || (chi && (r.players != 4 || r.me != (r.offeredBy+1)%4)) {
		return round{}, ""
	}
	sim := *r
	sim.nextSeat = (r.me + 1) % r.players
	p := *r.p
	sim.p = &p
	p.HandTiles34 = slices.Clone(p.HandTiles34)
	p.NumRedFives = slices.Clone(p.NumRedFives)
	p.DiscardTiles = slices.Clone(p.DiscardTiles)
	if !sim.remove(a, ra, false) || !sim.remove(b, rb, false) {
		return round{}, ""
	}
	if red {
		p.NumRedFives[called/9]++
	}
	sim.forbidden = [34]bool{}
	sim.forbidden[called] = true
	name := "碰 " + tileName(called, red)
	m.MeldType = model.MeldTypePon
	if chi {
		m.MeldType = model.MeldTypeChi
		name = "用" + tileName(a, ra) + tileName(b, rb) + "吃"
		// Kuikae also excludes swapping opposite ends of a sequence.
		if called == m.Tiles[0] && called%9 < 6 {
			sim.forbidden[called+3] = true
		}
		if called == m.Tiles[2] && called%9 >= 3 {
			sim.forbidden[called-3] = true
		}
	}
	p.Melds = append(slices.Clip(p.Melds), m)
	return sim, name
}

func (r *round) callHint(current int, d danger) string {
	if current == 0 {
		return "已听牌 · 留意鸣牌后役种"
	}
	var best candidate
	var name string
	valid := false
	weak, breaksSimple := false, false
	seen := make(map[string]bool)
	for _, choice := range r.calls {
		if seen[choice] {
			continue
		}
		seen[choice] = true
		sim, label := r.tryCall(choice)
		if label == "" {
			continue
		}
		valid = true
		risk := d
		options := sim.candidates(&risk, new([14]candidate))
		if len(options) == 0 || risk.fold {
			continue
		}
		for _, c := range options {
			if c.shanten >= current || !c.viable() || c.furiten {
				continue
			}
			if c.path == "" {
				weak = true
				for _, t := range sim.p.Melds[len(sim.p.Melds)-1].Tiles {
					breaksSimple = breaksSimple || terminals>>t&1 != 0
				}
				continue
			}
			if name == "" || c.shanten < best.shanten || c.shanten == best.shanten && c.score > best.score {
				best, name = c, label
			}
			break
		}
	}
	if name != "" {
		return name + " → 打 " + tileName(best.discard, best.red) + " · " + shantenName(best.shanten) + " · " + best.path
	}
	if breaksSimple {
		return "建议跳过 · 无法断幺九，其他役难成"
	}
	if weak {
		return "建议跳过 · 有役进张太少"
	}
	if valid {
		return "建议跳过 · 留意役种与进张"
	}
	return ""
}

// Assess the actual discard after the call. Do not credit riichi, dora,
// replacement wins or a hypothetical additional call as a future yaku.
func (r *round) openPath(c *candidate) string {
	if !c.viable() || c.furiten {
		return ""
	}
	if c.shanten == 0 {
		if c.partWait && c.count < 2 {
			return ""
		}
		return fmt.Sprintf("有役待牌 %d 枚", c.count)
	}
	p := *r.p
	tiles := [34]int(p.HandTiles34)
	tiles[c.discard]--
	p.HandTiles34 = tiles[:]
	if c.shanten == 1 {
		good, wins := r.openImprovements(p, c)
		// A few lucky completions are poor compensation for opening the
		// hand. Require coverage of at least half the structural outs.
		if good < 4 || 2*good < c.count || wins < 2*good {
			return ""
		}
		// Compare acceptable lines by live yaku coverage and eventual wait
		// size. Keep the wait bonus bounded for unusually wide shapes.
		c.openWeight = float64(good) / float64(c.count) * (0.75 + 0.0625*min(8, float64(wins)/float64(good)))
		return fmt.Sprintf("有役进张 %d 枚", good)
	}

	// Farther from tenpai, only recommend a concrete, sustainable route.
	value := func(t int) bool { return t >= 31 || t == p.RoundWindTile || t == p.SelfWindTile }
	var used uint64
	pairs, runs := len(p.Melds), false
	for _, m := range p.Melds {
		if m.MeldType == model.MeldTypeChi {
			runs = true
		} else if value(m.Tiles[0]) {
			return "役牌"
		}
		for _, t := range m.Tiles {
			used |= 1 << t
		}
	}
	for t, n := range tiles {
		if n == 0 {
			continue
		}
		if n >= 3 && value(t) {
			return "役牌"
		}
		if n >= 3 || n == 2 && p.LeftTiles34[t] > 0 {
			pairs++
		}
		used |= 1 << t
	}
	if used&terminals == 0 && copies(c.mask&^terminals, p.LeftTiles34)*2 >= c.count {
		return "断幺九方向"
	}
	if !runs && pairs >= 5 {
		return "对对和方向"
	}
	for suit := range 3 {
		allowed := uint64(511)<<(9*suit) | 0x7f<<27
		if used&^allowed == 0 && copies(c.mask&allowed, p.LeftTiles34)*2 >= c.count {
			return "染手方向"
		}
	}
	return ""
}

// For every improving draw, choose the discard with the most live,
// yaku-bearing ron tiles. A discarded tile on either side of a partial
// wait creates furiten. Count each draw once, even with multiple choices.
func (r *round) openImprovements(p model.PlayerInfo, c *candidate) (good, wins int) {
	left := [34]int(p.LeftTiles34)
	p.LeftTiles34 = left[:]
	p.IsTsumo, p.IsRiichi = false, false
	h := newHand(p.HandTiles34, len(p.Melds))
	river := uint64(1) << c.discard
	for _, t := range p.DiscardTiles {
		river |= 1 << t
	}
	for mask := c.mask; mask != 0; mask &= mask - 1 {
		t := bits.TrailingZeros64(mask)
		n := left[t]
		if n == 0 {
			continue
		}
		if !r.firstDeadline.IsZero() && time.Now().After(r.firstDeadline) {
			return 0, 0
		}
		left[t]--
		p.HandTiles34[t]++
		best := 0
		next := h.add(t)
		for z, k := range p.HandTiles34 {
			if k == 0 || z == t {
				continue
			}
			line := next.remove(z, k).solve()
			if line.shanten() != 0 || line.mask()&(river|1<<z) != 0 || copies(line.mask(), left[:]) <= best {
				continue
			}
			p.HandTiles34[z]--
			best = max(best, copies(yakuMask(p, line.mask()), left[:]))
			p.HandTiles34[z]++
		}
		p.HandTiles34[t]--
		left[t]++
		if best > 0 {
			good += n
			wins += n * best
		}
	}
	return
}
