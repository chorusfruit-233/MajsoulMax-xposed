package main

import (
	"fmt"
	"math"
	"math/bits"
	"strings"

	"github.com/EndlessCheng/mahjong-helper/util"
	"github.com/EndlessCheng/mahjong-helper/util/model"
)

// The hand picker uses plain notation, e.g. 1m2m3m or 123m. Read
// each group once without allocating a temporary string for every tile.
// Hands with declared melds still use the upstream notation parser.
func plainHand(hand string) *model.PlayerInfo {
	tiles := make([]int, 34)
	var red [3]int
	start := 0
	for i := 0; i < len(hand); i++ {
		c := hand[i]
		if c >= '0' && c <= '9' {
			continue
		}
		if c == ' ' && i == start {
			start++
			continue
		}
		suit := strings.IndexByte("mpsz", c|0x20)
		if suit < 0 || start == i {
			return nil
		}
		for _, d := range hand[start:i] {
			n := int(d - '0')
			if suit == 3 && (n == 0 || n > 7) {
				return nil
			}
			if n == 0 {
				red[suit]++
				n = 5
			}
			t := suit*9 + n - 1
			tiles[t]++
			if tiles[t] > 4 {
				return nil
			}
		}
		start = i + 1
	}
	if start != len(hand) {
		return nil
	}
	p := model.NewSimplePlayerInfo(tiles, nil)
	copy(p.NumRedFives, red[:])
	return p
}

func practice(hand string) advice { return practiceWith(hand, nil, false) }

func practiceWith(hand string, plan *search, neural bool) advice {
	return practiceFor(hand, plan, neural, 4)
}

func practiceFor(hand string, plan *search, neural bool, players int) advice {
	if players == 0 {
		players = 4
	}
	bad := advice{Heading: "请检查手牌", Note: "输入 13 或 14 张牌，同一种牌最多四张。", Invalid: true}
	hand = strings.TrimSpace(hand)
	if len(hand) > 96 || strings.Count(hand, "#") > 1 || strings.HasSuffix(hand, "#") {
		return bad
	}
	var p *model.PlayerInfo
	var reds []int
	if concealed, _, melds := strings.Cut(hand, "#"); melds {
		for _, c := range hand {
			if !strings.ContainsRune(" 0123456789mpszMPSZ#", c) {
				return bad
			}
		}
		var err error
		p, err = util.ParseHumanTilesWithMelds(hand)
		if err != nil || len(p.Melds) > 4 {
			return bad
		}
		for _, m := range p.Melds {
			if !validMeld(m.Tiles, m.MeldType == model.MeldTypeChi) {
				return bad
			}
		}
		_, reds, err = util.StrToTiles34(concealed)
		if err != nil {
			return bad
		}
	} else {
		p = plainHand(hand)
		if p == nil {
			return bad
		}
		reds = p.NumRedFives
	}
	n := util.CountOfTiles34(p.HandTiles34) + 3*len(p.Melds)
	if n != 13 && n != 14 || players != 3 && players != 4 {
		return bad
	}
	if players == 3 {
		bad.Note = "三麻只有一万、九万，不能吃牌，赤五筒和赤五索各最多一张。"
		for _, m := range p.Melds {
			if m.MeldType == model.MeldTypeChi {
				return bad
			}
		}
		for t := 1; t < 8; t++ {
			if p.LeftTiles34[t] != 4 {
				return bad
			}
			p.LeftTiles34[t] = 0
		}
		if p.NumRedFives[1] > 1 || p.NumRedFives[2] > 1 {
			return bad
		}
	}
	p.IsParent = true
	r := round{p: p, players: players, nextSeat: 1, preview: true, neural: neural}
	r.canNorth = players == 3 && n == 14 && p.HandTiles34[30] > 0
	r.setWall(nil, openingWall(r.players))
	copy(r.red[:], reds)
	a := r.analyzeWith(plan)
	a.Context = "东家"
	if players == 3 {
		a.Context += " · 三麻"
	}
	if neural && n == 14 && len(p.Melds) == 0 && plan != nil && a.Heading != "和牌形" {
		a.Mortal = r.practiceMortal()
	}
	return a
}

var tileLabels = func() [34]string {
	var names [34]string
	for t := range 27 {
		names[t] = string([]rune("一二三四五六七八九")[t%9]) + string([]rune("万筒索")[t/9])
	}
	copy(names[27:], []string{"东风", "南风", "西风", "北风", "白板", "发财", "红中"})
	return names
}()

func tileName(t int, red bool) string {
	if red {
		return "赤" + tileLabels[t]
	}
	return tileLabels[t]
}

// Keep each name intact so Android can substitute the tile artwork.
func waitNames(mask uint64, left []int) (string, int) {
	for remaining := mask; remaining != 0; remaining &= remaining - 1 {
		t := bits.TrailingZeros64(remaining)
		if left[t] == 0 {
			mask &^= 1 << t
		}
	}
	count := bits.OnesCount64(mask)
	if count == 0 {
		return "有效牌已全部可见", 0
	}
	var out strings.Builder
	out.Grow(12 * count)
	for mask != 0 {
		t := bits.TrailingZeros64(mask)
		mask &= mask - 1
		if out.Len() != 0 {
			out.WriteByte(' ')
			if count <= 4 {
				out.WriteByte(' ')
			}
		}
		out.WriteString(tileLabels[t])
		if count <= 4 {
			out.WriteString("×")
			out.WriteByte('0' + byte(left[t]))
		}
	}
	return out.String(), count
}

func shantenName(n int) string {
	if n <= 0 {
		return "听牌"
	}
	return fmt.Sprintf("%d 向听", n)
}

// mahjong-helper covers regular shapes and seven pairs. Include thirteen
// orphans for a concealed hand, merging waits when both paths are tied.
func orphans(ts []int) int {
	n, pair := 13, 0
	for _, t := range util.YaochuTiles {
		if ts[t] > 0 {
			n--
		}
		if ts[t] > 1 {
			pair = 1
		}
	}
	return n - pair
}

// An open completed shape without a yaku still needs a discard. Live
// win prompts take precedence, including special last-tile situations.
func (r *round) hasWinningYaku() bool {
	if !r.p.IsNaki() {
		return true
	}
	p := *r.p
	p.IsTsumo = true
	for t, n := range p.HandTiles34 {
		if n == 0 {
			continue
		}
		p.WinTile = t
		if util.CalcPoint(&p).Point > 0 {
			return true
		}
	}
	return false
}

func (r *round) analyze() advice { return r.analyzeWith(nil) }

func (r *round) analyzeWith(plan *search) advice {
	wind := util.MahjongZH[r.p.RoundWindTile]
	a := advice{Context: wind + string([]rune("一二三四")[r.dealer]) + "局"}
	if r.neural {
		a.Neural = neuralStatus(0, 0)
	}
	if r.players == 3 {
		a.Context += " · 三麻"
	}
	if r.ron || r.tsumo {
		a.Heading = "可荣和"
		if r.tsumo {
			a.Heading = "可自摸"
		}
		a.Note = "以游戏提供的操作为准"
		if r.neural && r.players == 4 {
			a.Neural = ""
			if r.ron {
				a.Note = "跳过荣和会造成同巡振听"
				if r.p.IsRiichi {
					a.Note = "立直后跳过荣和，本局只能自摸"
				}
			}
		}
		return a
	}
	h := r.p.HandTiles34
	if util.CountOfTiles34(h)%3 == 2 && (util.IsAgari(h) || (len(r.p.Melds) == 0 && orphans(h) == -1)) && r.hasWinningYaku() {
		a.Heading = "和牌形"
		a.Note = "请确认役种和游戏可用操作"
		return a
	}
	d := r.pressure()
	options := r.candidates(&d, new([14]candidate))
	if len(options) == 0 {
		return outOfSync
	}
	if r.suggestNorth(options, d) {
		a.Heading = "建议拔北"
		a.Note = "拔北增加宝牌，补摸后再选切牌"
		a.Defense = d.describe(r)
		return a
	}
	if r.neural {
		r.rankNeural(options, d)
	}
	a = r.describe(a, d, options)
	if plan != nil {
		plan.prepare(r, d, options)
		if plan.limit == 0 && !d.fold && len(r.calls) == 0 {
			r.shortForecast(&a, options[0])
		}
	}
	return a
}

// A nuki leaves the same concealed shape as removing North, followed by a
// replacement draw. Only act on a live offer, never on a guessed operation.
func (r *round) suggestNorth(options []candidate, d danger) bool {
	const north = 30
	if r.players != 3 || !r.canNorth || r.p.HandTiles34[north] == 0 || r.p.LeftDrawTilesCount == 0 {
		return false
	}
	best := options[0]
	for _, c := range options {
		if c.discard != north {
			continue
		}
		// Riichi permits extracting only the just-drawn North. Avoid
		// breaking tenpai, a pair needed for the shape or a kokushi hand.
		if r.p.IsRiichi {
			return r.drawn == "4z"
		}
		if best.discard == north {
			return true
		}
		if d.fold || best.orphans || c.shanten > best.shanten || !c.viable() ||
			best.shanten == 0 && (c.count < best.count || c.furiten && !best.furiten) {
			return false
		}
		return r.p.HandTiles34[north] == 1 || c.count >= best.count
	}
	return false
}

func (r *round) describe(a advice, d danger, options []candidate) advice {
	best := options[0]
	if r.neural {
		a.Neural = neuralStatus(best.predictedGain, best.predictedDraws)
	}
	a.Heading = shantenName(best.shanten)
	if best.discard >= 0 {
		prefix := "打 "
		if r.p.IsRiichi {
			prefix = "摸切 "
		}
		a.Heading = prefix + tileName(best.discard, best.red)
		a.Metric = shantenName(best.shanten)
	} else if r.p.IsRiichi {
		a.Heading = "已立直"
	}
	names, n := waitNames(best.mask, r.p.LeftTiles34)
	a.Counts = fmt.Sprintf("%d 种 · %d 枚", n, best.count)
	a.Waits = names
	if !d.fold && best.choice.reason != "" {
		a.Decision, a.Reason = "建议暗听", best.choice.reason
		if best.choice.declare {
			a.Decision = "建议立直"
		}
	}
	var alternatives []string
	for _, c := range options[1:] {
		if len(alternatives) == 2 {
			break
		}
		if c.shanten != best.shanten || !c.viable() || c.furiten || (d.fold && !d.safe[c.discard]) || best.path != "" && c.path == "" {
			continue
		}
		alternatives = append(alternatives, fmt.Sprintf("%s %d枚", tileName(c.discard, c.red), c.count))
	}
	if len(alternatives) > 0 {
		a.Other = "备选  " + strings.Join(alternatives, "  ·  ")
	}
	switch {
	case d.fold:
		a.Note = "优先防守 · 选择现物"
	case best.count == 0 && best.shanten == 0:
		a.Note = "待牌已见尽"
	case best.furiten && best.noYaku:
		a.Note = "振听 · 副露无役"
	case best.furiten:
		a.Note = "振听 · 请留意自摸机会"
	case best.noYaku:
		a.Note = "副露无役风险 · 留意役种"
	case best.partWait:
		a.Note = "片听 · 仅列有役待牌"
	case best.orphans:
		a.Note = "国士无双方向"
	case best.shanten == 0 && !r.p.IsNaki() && !r.p.IsRiichi && r.me >= 0:
		a.Note = r.declarationNote(best)
	case best.point > 0 && !math.IsInf(best.point, 0) && r.players == 4:
		label := "立直估点"
		if r.p.IsNaki() {
			label = "荣和估点"
		}
		a.Note = fmt.Sprintf("%s  %.0f 点", label, math.Round(best.point/100)*100)
	}
	if best.shanten > 0 {
		a.Depth = 1
	}
	if best.progress > 0 {
		a.Depth = 2
	}
	if best.progress > 0 && a.Note == "" {
		label := "两摸内降低向听数"
		if best.shanten == 1 {
			label = "两摸内听牌"
		}
		a.Note = fmt.Sprintf("%s 约 %d.%d%%", label, best.progress/10, best.progress%10)
	}
	if len(r.calls) > 0 && best.discard < 0 && !r.p.IsRiichi {
		a.Other = r.callHint(best.shanten, d)
	}
	a.Defense = d.describe(r)
	return a
}

// Fixed waits require no sampling, even for a long wall. A completed
// two-draw enumeration already reaches the end of a short wall.
func (r *round) shortForecast(a *advice, best candidate) {
	total := util.CountOfTiles34(r.p.LeftTiles34)
	draws := min(r.remainingDraws(), total)
	switch {
	case draws == 0:
		a.Depth = 0
		a.Forecast = "已无后续自摸"
	case best.shanten == 0 && best.viable():
		miss := 1.0
		for i := range draws {
			miss *= float64(max(0, total-best.count-i)) / float64(total-i)
		}
		a.Depth = draws
		a.Forecast = fmt.Sprintf("保持待牌 · %d 摸内自摸约 %.0f%%", draws, 100*(1-miss))
	case draws == 1 && best.shanten > 0 && best.viable():
		label := "改善"
		if best.shanten == 1 {
			label = "听牌"
		}
		a.Forecast = fmt.Sprintf("最后一摸%s约 %.0f%%", label, 100*float64(best.count)/float64(total))
	case draws == 2 && a.Depth == 2:
		a.Forecast = "剩余两摸已全部枚举"
	}
}
