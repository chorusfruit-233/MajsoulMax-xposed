package main

import (
	"cmp"
	"math"
	"math/bits"
	"slices"
	"time"

	"github.com/EndlessCheng/mahjong-helper/util"
	"github.com/EndlessCheng/mahjong-helper/util/model"
)

type candidate struct {
	predictedGain                           float64
	predictedDraws                          int
	path                                    string
	openWeight                              float64
	choice                                  declaration
	discard, shanten, count, dora           int
	red, furiten, noYaku, partWait, orphans bool
	mask                                    uint64 // improvement tiles, filtered to legal wins for a partial wait
	point, score                            float64
	progress                                int // tenths of a percent, zero if no two-draw search
}

func copies(mask uint64, left []int) (n int) {
	for mask != 0 {
		n += left[bits.TrailingZeros64(mask)]
		mask &= mask - 1
	}
	return
}

func waits(mask uint64, left []int) util.Waits {
	w := make(util.Waits, bits.OnesCount64(mask))
	for mask != 0 {
		t := bits.TrailingZeros64(mask)
		w[t] = left[t]
		mask &= mask - 1
	}
	return w
}

// Score open waits individually. A dora tile alone is not a yaku. Keep
// the original structural mask for furiten even when a side cannot win.
func yakuMask(p model.PlayerInfo, mask uint64) uint64 {
	var valid uint64
	for mask != 0 {
		t := bits.TrailingZeros64(mask)
		mask &= mask - 1
		if p.LeftTiles34[t] == 0 {
			continue
		}
		p.HandTiles34[t]++
		p.WinTile = t
		point := util.CalcPoint(&p).Point
		p.HandTiles34[t]--
		if point > 0 {
			valid |= 1 << t
		}
	}
	return valid
}

func (r *round) evaluate(h hand, t int, red bool, d *danger) candidate {
	p := r.p
	if t >= 0 {
		h = h.remove(t, p.HandTiles34[t])
		p.DiscardTile(t, red)
		defer p.UndoDiscardTile(t, red)
	}
	result := h.solve()
	c := candidate{discard: t, red: red, shanten: result.shanten(), mask: result.mask(), dora: p.CountDora()}
	c.count = copies(c.mask, p.LeftTiles34)
	c.orphans = len(p.Melds) == 0 && orphans(p.HandTiles34) == c.shanten && c.mask&^terminals == 0
	if c.shanten != 0 {
		return c
	}
	w := waits(c.mask, p.LeftTiles34)
	c.furiten = r.furiten || p.IsFuriten(w)
	if c.count == 0 {
		return c
	}
	closed := r.me >= 0 && !p.IsNaki() && !p.IsRiichi
	if closed {
		r.closedWait(&c, d)
	} else if c.orphans {
		c.point = float64(util.CalcPointRon(0, 0, 1, p.IsParent))
	} else if r.me >= 0 {
		if p.IsNaki() {
			valid := yakuMask(*p, c.mask)
			n := copies(valid, p.LeftTiles34)
			c.noYaku = n == 0
			c.partWait = n > 0 && n < c.count
			if c.noYaku {
				return c
			}
			c.mask, c.count = valid, n
			c.point, _ = util.CalcAvgPoint(*p, w)
			w = waits(valid, p.LeftTiles34)
		} else {
			c.point, _ = util.CalcAvgRiichiPoint(*p, w)
		}
	}
	// The upstream estimates are averages, not exact payments. Quantize
	// them so random Go map iteration cannot break otherwise exact ties.
	c.point = math.Round(c.point)
	rate := 0.0
	if !c.orphans {
		rate = math.Round(util.CalculateAvgAgariRate(w, p)*100) / 100
	}
	c.score = (float64(c.count) + 0.15*rate) * math.Sqrt(max(c.point, 1000)/3900)
	if c.furiten {
		c.score *= 0.4
	} else if closed && !c.orphans && !c.choice.declare {
		// Tsumo-only copies are less accessible than ron-capable ones.
		c.score *= 0.4 + 0.6*float64(copies(c.choice.ronMask, p.LeftTiles34))/float64(c.count)
	}
	return c
}

func (c *candidate) viable() bool { return c.count > 0 && !c.noYaku }

// Reuse a private scoring state for all branches of a single decision.
func (r *round) scorer(tiles []int) *model.PlayerInfo {
	p := *r.p
	p.HandTiles34 = tiles
	p.NumRedFives = make([]int, 3)
	p.IsTsumo = true
	p.IsRiichi = !p.IsNaki() && !r.lowScore && (!r.wallKnown || p.LeftDrawTilesCount-r.drawDistance() >= 4)
	return &p
}

// Rate the actual winning shapes reachable from one-shanten. Use
// bounded value weights so a rare large payment cannot dominate the
// entire turn. Compute self-draw points, including retained red fives.
// In sanma the upstream four-player payment tables do not apply.
func (r *round) winQuality(p *model.PlayerInfo, mask uint64, z, draw int, furiten bool) int {
	tiles := p.HandTiles34
	tiles[z]--
	// Normal fives are discarded before red ones. Meld dora are retained.
	for suit, n := range r.red {
		p.NumRedFives[suit] = r.p.NumRedFives[suit] - max(0, n-tiles[9*suit+4])
	}
	tiles[draw]++
	kokushi := len(p.Melds) == 0 && orphans(p.HandTiles34) == 0
	value := 0
	for mask != 0 {
		t := bits.TrailingZeros64(mask)
		mask &= mask - 1
		n := p.LeftTiles34[t]
		if draw == t {
			n--
		}
		if n <= 0 {
			continue
		}
		weight := 10
		if kokushi {
			weight = 16
		} else {
			p.WinTile = t
			tiles[t]++
			points := util.CalcPoint(p).Point
			tiles[t]--
			if points == 0 {
				continue
			}
			if r.players == 4 && r.me >= 0 {
				// Normalize a dealer's larger payment to the same scale.
				if p.IsParent {
					points = points * 2 / 3
				}
				weight = clampValue(points)
			}
		}
		value += n * weight
	}
	tiles[draw]--
	tiles[z]++
	if furiten {
		value /= 2
	}
	return value
}

func clampValue(points int) int {
	return min(16, max(7, int(math.Round(10*math.Sqrt(float64(points)/3900)))))
}

// For each possible first draw, remember the best legal second discard.
// A neutral draw may always be discarded again without changing the hand.
type continuation struct {
	same     [34]uint8
	advanced [34]uint16 // in tenths of an effective tile
}

func (f *continuation) record(c *candidate, t, shanten, count, value int) {
	if c.mask>>t&1 == 0 {
		if shanten == c.shanten {
			f.same[t] = max(f.same[t], uint8(count))
		}
	} else if shanten == c.shanten-1 {
		f.advanced[t] = max(f.advanced[t], uint16(value))
	}
}

func (f *continuation) score(c *candidate, left []int, total int) {
	any := c.count * (total - 1)
	second := 0
	for t, n := range left {
		if c.mask>>t&1 == 0 {
			any += n * max(c.count, int(f.same[t]))
		} else {
			second += n * int(f.advanced[t])
		}
	}
	c.progress = (1000*any + total*(total-1)/2) / (total * (total - 1))
	// Expected progress over two draws, with a bias for speed: a hand
	// can end before the second draw. Discount furiten continuations.
	c.score = 0.25*float64(c.count) + 0.75*(float64(any)+0.1*float64(second))/float64(total-1)
}

// Discard x, draw t, discard z yields the same shape as discarding z
// first. Solve this unordered pair once, but keep the two first-draw
// policies separate. A forbidden first discard is still legal next turn.
func (r *round) lookahead(h hand, options []candidate, target, total int) {
	p := r.p
	var draws, river uint64
	for t, n := range p.LeftTiles34 {
		if n > 0 {
			draws |= 1 << t
		}
	}
	for _, t := range p.DiscardTiles {
		river |= 1 << t
	}
	// Slot 34 is the no-discard case when the player holds 13 tiles.
	var byTile [35]*candidate
	var future [35]continuation
	for i := range options {
		if options[i].shanten == target {
			idx := options[i].discard
			if idx < 0 {
				idx = 34
			}
			byTile[idx] = &options[i]
		}
	}
	tiles := [34]int(p.HandTiles34)
	var scorer *model.PlayerInfo
	if target == 1 {
		scorer = r.scorer(tiles[:])
	}
	for x, c := range byTile {
		if c == nil {
			continue
		}
		after := h
		if x != 34 {
			after = h.remove(x, tiles[x])
			tiles[x]--
		}
		for z, n := range tiles {
			if n == 0 || z < x && byTile[z] != nil {
				continue
			}
			if !r.firstDeadline.IsZero() && time.Now().After(r.firstDeadline) {
				// No candidate gets a partial score. Keep the one-draw ranking.
				return
			}
			base := after.remove(z, n)
			prof := base.profiles()
			first := join(&prof[0], &prof[1], base.melds)
			last := join(&prof[2], &prof[3], base.melds)
			partial := base.special(complete(&first, &last, base.melds))
			// Removing z can cost one tile. In that case only an effective
			// draw for this 12-tile shape can get back to the target.
			possible := draws
			if partial.shanten() > target {
				possible &= partial.mask()
			}
			for s := range 4 {
				group := possible & (uint64(511) << (s * 9))
				if group == 0 {
					continue
				}
				other := &last
				if s >= 2 {
					other = &first
				}
				rest := join(other, &prof[s^1], base.melds)
				for group != 0 {
					t := bits.TrailingZeros64(group)
					group &= group - 1
					next := base.add(t)
					res := next.special(shapes.finish(s, next.code[s], &rest, base.melds))
					mask := res.mask()
					// Drawing t makes one fewer copy available, even when
					// the resulting hand is still waiting for that same tile.
					count := copies(mask, p.LeftTiles34) - int(mask>>t&1)
					value := 10 * count
					if res.shanten() == 0 && count > 0 {
						furiten := mask&(river|1<<x|1<<z) != 0
						// An upper bound of 1.6x per copy lets us skip
						// payment calculations that cannot affect either policy.
						bound := 16 * count
						if furiten {
							bound /= 2
						}
						if bound <= int(future[x].advanced[t]) && (byTile[z] == nil || bound <= int(future[z].advanced[t])) {
							continue
						}
						value = r.winQuality(scorer, mask, z, t, furiten)
					}
					future[x].record(c, t, res.shanten(), count, value)
					if z != x && byTile[z] != nil {
						future[z].record(byTile[z], t, res.shanten(), count, value)
					}
				}
			}
		}
		if x != 34 {
			tiles[x]++
		}
	}
	for x, c := range byTile {
		if c != nil {
			future[x].score(c, p.LeftTiles34, total)
		}
	}
}

func (r *round) candidates(d *danger, buf *[14]candidate) []candidate {
	p := r.p
	h := newHand(p.HandTiles34, len(p.Melds))
	total := util.CountOfTiles34(p.LeftTiles34)
	draws := r.remainingDraws()
	twoDraws := total >= 2 && draws >= 2
	if util.CountOfTiles34(p.HandTiles34)%3 == 1 {
		options := []candidate{r.evaluate(h, -1, false, d)}
		if n := options[0].shanten; n > 0 && twoDraws && !p.IsRiichi && len(r.calls) == 0 {
			r.lookahead(h, options, n, total)
		}
		return options
	}
	if p.IsRiichi {
		t, red := tile(r.drawn)
		if t < 0 || p.HandTiles34[t] == 0 {
			return nil
		}
		return []candidate{r.evaluate(h, t, red, d)}
	}
	options := buf[:0]
	closest, live := 99, 99
	for t, n := range p.HandTiles34 {
		if n == 0 || r.forbidden[t] {
			continue
		}
		c := r.evaluate(h, t, r.onlyRed(t), d)
		closest = min(closest, c.shanten)
		if c.viable() {
			live = min(live, c.shanten)
		}
		options = append(options, c)
	}
	// Do not cling to an exhausted wait or a hand that cannot win.
	// Preserve formal tenpai near exhaustive draw.
	target := closest
	if live != 99 && !(closest == 0 && draws == 0) {
		target = live
	}
	// Use the same yaku check for a proposed call and the real turn
	// immediately after it. Never let a generic speed estimate overrule it.
	callTurn := len(r.calls) > 0 || r.last.name == "meld"
	if p.IsNaki() && callTurn {
		for i := range options {
			if options[i].shanten == target {
				options[i].path = r.openPath(&options[i])
			}
		}
	}
	if target > 0 && twoDraws && len(r.calls) == 0 {
		r.lookahead(h, options, target, total)
	}
	for i := range options {
		c := &options[i]
		if c.shanten > 0 {
			if c.progress == 0 {
				c.score = float64(c.count)
			}
			// Retain valuable tiles when efficiency is close. Reduce
			// their influence as the wall runs out.
			bonus := 0.085
			if draws < 3 {
				bonus = 0.03
			}
			c.score *= 1 + bonus*float64(min(c.dora, 5))
			if c.openWeight > 0 {
				c.score *= c.openWeight
			}
		}
		c.score = d.adjust(*c)
	}
	prefer := func(a, b candidate) int {
		if d.fold && d.safe[a.discard] != d.safe[b.discard] {
			return firstIf(d.safe[a.discard])
		}
		if (a.shanten == target) != (b.shanten == target) {
			return firstIf(a.shanten == target)
		}
		if a.shanten != b.shanten {
			return a.shanten - b.shanten
		}
		if a.viable() != b.viable() {
			return firstIf(a.viable())
		}
		if a.furiten != b.furiten {
			return firstIf(!a.furiten)
		}
		if (a.path != "") != (b.path != "") {
			return firstIf(a.path != "")
		}
		if a.score != b.score {
			return cmp.Compare(b.score, a.score)
		}
		if a.count != b.count {
			return b.count - a.count
		}
		if a.dora != b.dora {
			return b.dora - a.dora
		}
		return r.releasePriority(b.discard) - r.releasePriority(a.discard)
	}
	slices.SortStableFunc(options, prefer)
	if len(options) > 0 && d.shouldFold(options[0], r) {
		d.fold = true
		slices.SortStableFunc(options, prefer)
	}
	return options
}

// Break genuine efficiency ties by keeping live value honors and central
// tiles. An exhausted honor has no prospect of forming another set.
func (r *round) releasePriority(t int) int {
	if t >= 27 {
		if r.p.LeftTiles34[t] == 0 {
			return 8
		}
		if t == r.p.SelfWindTile && t == r.p.RoundWindTile {
			return 3
		}
		if t >= 31 || t == r.p.SelfWindTile || t == r.p.RoundWindTile {
			return 4
		}
		return 7
	}
	return 4 - min(t%9, 8-t%9)
}

func firstIf(preferred bool) int {
	if preferred {
		return -1
	}
	return 1
}
