package main

import (
	"sort"
	"strings"

	"github.com/EndlessCheng/mahjong-helper/util"
)

// Sum exposure against all riichi players. The upstream rates already
// include dora; a dealer hit is more expensive. These are ranking weights,
// not calibrated deal-in probabilities (in particular in three-player play).
type danger struct {
	seats []string
	risk  [34]float64
	safe  [34]bool
	fold  bool
}

func (r *round) pressure() (d danger) {
	if r.me < 0 || r.p.IsRiichi {
		return
	}
	for i, o := range r.rivals {
		if i == r.me || !o.ready {
			continue
		}
		seat := 27 + (i-r.dealer+r.players)%r.players
		d.seats = append(d.seats, util.MahjongZH[seat])
		rates := util.CalculateRiskTiles34(min(max(o.turns, 1), util.MaxTurns), o.safe[:], r.p.LeftTiles34, r.p.DoraTiles, r.p.RoundWindTile, seat)
		for t, rate := range rates {
			d.safe[t] = (len(d.seats) == 1 || d.safe[t]) && o.safe[t]
			if i == r.dealer {
				rate *= 1.5
			}
			d.risk[t] += rate
		}
	}
	return
}

func (d *danger) adjust(c candidate) float64 {
	if len(d.seats) == 0 || c.discard < 0 {
		return c.score
	}
	// A valuable tenpai hand can push harder than a distant cheap hand.
	penalty := 0.08
	if c.shanten == 0 {
		penalty = 0.025
	} else if c.shanten == 1 {
		penalty = 0.05
	}
	risk := d.risk[c.discard]
	if c.red {
		risk *= 1.25
	}
	return c.score / (1 + risk*penalty)
}

func (d *danger) shouldFold(best candidate, r *round) bool {
	if len(d.seats) == 0 || best.discard < 0 || d.safe[best.discard] {
		return false
	}
	if best.shanten < 2 && best.viable() && !(best.shanten == 1 && len(d.seats) >= 2 && best.dora < 2 && best.count < 12) {
		return false
	}
	if d.risk[best.discard] < 4 {
		return false
	}
	for t, n := range r.p.HandTiles34 {
		if n > 0 && !r.forbidden[t] && d.safe[t] {
			return true
		}
	}
	return false
}

func (d *danger) describe(r *round) string {
	if len(d.seats) == 0 {
		return ""
	}
	var hand []int
	for t, n := range r.p.HandTiles34 {
		if n > 0 && !r.forbidden[t] {
			hand = append(hand, t)
		}
	}
	sort.SliceStable(hand, func(i, j int) bool {
		a, b := hand[i], hand[j]
		if d.safe[a] != d.safe[b] {
			return d.safe[a]
		}
		return d.risk[a] < d.risk[b]
	})
	msg := strings.Join(d.seats, "、") + "家立直"
	if len(hand) == 0 {
		return msg
	}
	if !d.safe[hand[0]] {
		return msg + " · 较低风险 " + tileName(hand[0], r.onlyRed(hand[0]))
	}
	var safe []string
	for _, t := range hand {
		if !d.safe[t] || len(safe) == 3 {
			break
		}
		safe = append(safe, tileName(t, r.onlyRed(t)))
	}
	return msg + " · 现物 " + strings.Join(safe, " ")
}
