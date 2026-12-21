package main

import (
	"fmt"
	"math/bits"

	"github.com/EndlessCheng/mahjong-helper/util"
)

// Both values use the same basis: live-copy-weighted ron points, without
// ippatsu, ura or tsumo. A closed hand can still win by self-draw on a
// wait with no ron yaku. Keep those tiles in the structural wait.
type declaration struct {
	ronMask      uint64 // waits with a yaku before declaring
	dama, riichi int
	declare      bool
	reason       string
}

func (r *round) riichiBlock(c *candidate) string {
	switch {
	case r.lowScore:
		return "点数不足 1000，不能立直"
	case r.wallKnown && r.p.LeftDrawTilesCount < 4:
		return "余牌不足 4 张，不能立直"
	case r.noRiichi:
		return "本巡没有立直选项"
	case len(r.riichiTiles) > 0:
		for _, s := range r.riichiTiles {
			if t, red := tile(s); t == c.discard && red == c.red {
				return ""
			}
		}
		return "打这张牌不能立直"
	}
	return ""
}

func (r *round) closedWait(c *candidate, d *danger) {
	choice := &c.choice
	// During other players' turns only describe the current wait. A
	// 13-tile practice hand represents the wait after a possible discard.
	deciding := c.discard >= 0 || r.preview
	if deciding {
		choice.reason = r.riichiBlock(c)
	}
	if c.furiten {
		if deciding && choice.reason == "" {
			choice.reason = "振听只能自摸，保留改听机会"
		}
		return
	}
	if c.orphans {
		c.point = float64(util.CalcPointRon(0, 0, 1, r.p.IsParent))
		if deciding && choice.reason == "" {
			choice.reason = "国士无双，立直不加点"
		}
		return
	}
	p := *r.p
	p.IsTsumo = false
	canDeclare := deciding && choice.reason == ""
	ronCount := 0
	for mask := c.mask; mask != 0; mask &= mask - 1 {
		t := bits.TrailingZeros64(mask)
		n := p.LeftTiles34[t]
		if n == 0 {
			continue
		}
		p.HandTiles34[t]++
		p.WinTile, p.IsRiichi = t, false
		if pt := util.CalcPoint(&p).Point; pt > 0 {
			choice.ronMask |= 1 << t
			choice.dama += pt * n
			ronCount += n
		}
		if canDeclare {
			p.IsRiichi = true
			choice.riichi += util.CalcPoint(&p).Point * n
		}
		p.HandTiles34[t]--
	}
	if ronCount > 0 {
		choice.dama = roundedRon(choice.dama, ronCount)
	}
	if canDeclare {
		choice.riichi = roundedRon(choice.riichi, c.count)
		choice.declare, choice.reason = r.chooseRiichi(c, ronCount, d)
	}
	c.point = float64(choice.dama)
	if choice.declare {
		c.point = float64(choice.riichi)
	}
}

func roundedRon(sum, count int) int {
	return (sum + 50*count) / (100 * count) * 100
}

// Prefer the added yaku and value on live waits. When the hand already
// has value, weigh the cost of locking in a weak wait and losing the
// ability to change course against riichi. This is a policy, not an EV.
func (r *round) chooseRiichi(c *candidate, ronCount int, d *danger) (bool, string) {
	good := c.count >= 5
	draws := r.remainingDraws()
	value := c.choice.dama
	mangan := util.CalcPointRon(5, 30, 0, r.p.IsParent)
	switch {
	case len(d.seats) >= 2 && (!good || ronCount == c.count):
		return false, "多家立直，保留防守余地"
	case !good && len(d.seats) > 0 && (ronCount > 0 || c.count <= 2):
		return false, "对手已立直，待牌少宜留退路"
	case draws <= 2 && (ronCount == c.count || !good):
		return false, "临近流局，保留千点棒"
	case c.count <= 1:
		return false, "仅余一枚，保留改听机会"
	case ronCount == 0:
		return true, "暗听无役，立直后可荣和"
	case ronCount < c.count:
		return true, "暗听只能荣和部分待牌"
	case value >= mangan:
		return false, "暗听已有满贯以上打点"
	case c.choice.riichi <= value:
		return false, "立直对荣和打点提升有限"
	case !good && value >= mangan/2:
		return false, "暗听已有打点，待牌少宜改听"
	case good:
		return true, "待牌充足，立直提高打点"
	default:
		return true, "暗听打点低，立直提高打点"
	}
}

func (r *round) declarationNote(c candidate) string {
	v := c.choice
	if v.ronMask == 0 && !v.declare {
		return "暗听无役 · 仅可自摸"
	}
	if v.ronMask != 0 && copies(v.ronMask, r.p.LeftTiles34) < c.count {
		tiles, _ := waitNames(v.ronMask, r.p.LeftTiles34)
		return "暗听可荣和  " + tiles
	}
	if r.players != 4 {
		return ""
	}
	switch {
	case v.riichi == 0:
		return fmt.Sprintf("暗听估点  %d 点", v.dama)
	case v.dama == 0:
		return fmt.Sprintf("立直估点  %d 点", v.riichi)
	default:
		return fmt.Sprintf("荣和约  暗听 %d  ·  立直 %d", v.dama, v.riichi)
	}
}
