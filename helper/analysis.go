package main

import (
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"

	"github.com/EndlessCheng/mahjong-helper/util"
	"github.com/EndlessCheng/mahjong-helper/util/model"
)

func practice(hand string) advice {
	bad := advice{Heading: "请检查手牌", Note: "输入 13 或 14 张牌，同一种牌最多四张。", Invalid: true}
	hand = strings.TrimSpace(hand)
	if len(hand) > 96 || strings.Count(hand, "#") > 1 || strings.HasSuffix(hand, "#") {
		return bad
	}
	for _, c := range hand {
		if !strings.ContainsRune(" 0123456789mpszMPSZ#", c) {
			return bad
		}
	}
	p, err := util.ParseHumanTilesWithMelds(hand)
	if err != nil || len(p.Melds) > 4 {
		return bad
	}
	for _, m := range p.Melds {
		if !validMeld(m.Tiles, m.MeldType == model.MeldTypeChi) {
			return bad
		}
	}
	n := util.CountOfTiles34(p.HandTiles34) + 3*len(p.Melds)
	if n != 13 && n != 14 {
		return bad
	}
	_, reds, err := util.StrToTiles34(strings.Split(hand, "#")[0])
	if err != nil {
		return bad
	}
	p.IsParent = true
	p.LeftDrawTilesCount = 69
	r := round{p: p, players: 4}
	copy(r.red[:], reds)
	a := r.analyze()
	a.Context = "东家"
	return a
}

func tileName(t int, red bool) string {
	if t >= 27 {
		return [...]string{"东风", "南风", "西风", "北风", "白板", "发财", "红中"}[t-27]
	}
	name := string([]rune("一二三四五六七八九")[t%9]) + string([]rune("万筒索")[t/9])
	if red {
		return "赤" + name
	}
	return name
}

// Group long runs by suit, keeping short waits readable as named tiles.
func waitNames(w util.Waits) string {
	tiles := w.AvailableTiles()
	if len(tiles) == 0 {
		return "有效牌已全部可见"
	}
	parts := []string{}
	if len(tiles) <= 4 {
		for _, t := range tiles {
			parts = append(parts, fmt.Sprintf("%s×%d", tileName(t, false), w[t]))
		}
	} else {
		for suit := 0; suit < 4; suit++ {
			var b strings.Builder
			for _, t := range tiles {
				if t/9 != suit {
					continue
				}
				if suit == 3 {
					b.WriteString(util.MahjongZH[t])
				} else {
					b.WriteRune([]rune("一二三四五六七八九")[t%9])
				}
			}
			if b.Len() == 0 {
				continue
			}
			if suit < 3 {
				b.WriteRune([]rune("万筒索")[suit])
			}
			parts = append(parts, b.String())
		}
	}
	return strings.Join(parts, "  ")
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

type candidate struct {
	discard                   int
	red                       bool
	shanten                   int
	waits                     util.Waits
	furiten, noYaku, partWait bool
	dora                      int
	point                     float64
	orphans                   bool
}

// Search one draw ahead so that a live turn does not pay the cost of the
// upstream CLI's full improvement tree for every possible discard.
func (r *round) evaluate(t int, red bool) candidate {
	p := r.p
	if t >= 0 {
		p.DiscardTile(t, red)
		defer p.UndoDiscardTile(t, red)
	}
	n, w := util.CalculateShantenAndWaits13(p.HandTiles34, p.LeftTiles34)
	c := candidate{discard: t, red: red, shanten: n, waits: w, dora: p.CountDora()}
	if len(p.Melds) == 0 {
		k := orphans(p.HandTiles34)
		if k <= n {
			if k < n {
				c.waits = util.Waits{}
				c.shanten = k
				c.orphans = true
			}
			for _, i := range util.YaochuTiles {
				p.HandTiles34[i]++
				if orphans(p.HandTiles34) < k {
					c.waits[i] = p.LeftTiles34[i]
				}
				p.HandTiles34[i]--
			}
		}
	}
	if c.shanten == 0 {
		c.furiten = r.furiten || p.IsFuriten(c.waits)
		if !c.orphans && c.waits.AllCount() > 0 && r.me >= 0 {
			if p.IsNaki() {
				point, wins := util.CalcAvgPoint(*p, c.waits)
				c.noYaku = len(wins) == 0
				c.partWait = !c.noYaku && len(wins) < len(c.waits.AvailableTiles())
				c.point = point
			} else {
				c.point, _ = util.CalcAvgRiichiPoint(*p, c.waits)
			}
		}
	}
	return c
}

func (r *round) candidates() []candidate {
	if util.CountOfTiles34(r.p.HandTiles34)%3 == 1 {
		return []candidate{r.evaluate(-1, false)}
	}
	if r.p.IsRiichi {
		t, red := tile(r.drawn)
		if t < 0 || r.p.HandTiles34[t] == 0 {
			return nil
		}
		return []candidate{r.evaluate(t, red)}
	}
	var options []candidate
	for t, n := range r.p.HandTiles34 {
		if n == 0 || r.forbidden[t] {
			continue
		}
		options = append(options, r.evaluate(t, r.onlyRed(t)))
	}
	sort.SliceStable(options, func(i, j int) bool {
		a, b := options[i], options[j]
		if a.shanten != b.shanten {
			return a.shanten < b.shanten
		}
		if a.noYaku != b.noYaku {
			return !a.noYaku
		}
		if (a.waits.AllCount() == 0) != (b.waits.AllCount() == 0) {
			return a.waits.AllCount() > 0
		}
		if a.furiten != b.furiten {
			return !a.furiten
		}
		if a.waits.AllCount() != b.waits.AllCount() {
			return a.waits.AllCount() > b.waits.AllCount()
		}
		if a.point != b.point {
			return a.point > b.point
		}
		if a.dora != b.dora {
			return a.dora > b.dora
		}
		// Prefer cutting a lone honor or terminal over a middle tile in a tie.
		return slices.Contains(util.YaochuTiles[:], a.discard) && !slices.Contains(util.YaochuTiles[:], b.discard)
	})
	return options
}

func (r *round) analyze() advice {
	wind := util.MahjongZH[r.p.RoundWindTile]
	a := advice{Context: wind + string([]rune("一二三四")[r.dealer]) + "局"}
	if r.players == 3 {
		a.Context += " · 三麻"
	}
	if r.ron || r.tsumo {
		a.Heading = "可荣和"
		if r.tsumo {
			a.Heading = "可自摸"
		}
		a.Note = "以游戏提供的操作为准"
		return a
	}
	h := r.p.HandTiles34
	if util.CountOfTiles34(h)%3 == 2 && (util.IsAgari(h) || (len(r.p.Melds) == 0 && orphans(h) == -1)) {
		a.Heading = "和牌形"
		a.Note = "请确认役种和游戏可用操作"
		return a
	}
	options := r.candidates()
	if len(options) == 0 {
		return outOfSync
	}
	best := options[0]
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
	a.Counts = fmt.Sprintf("%d 种 · %d 枚", len(best.waits.AvailableTiles()), best.waits.AllCount())
	a.Waits = waitNames(best.waits)
	var alternatives []string
	for _, c := range options[1:] {
		if len(alternatives) == 2 || c.shanten > best.shanten {
			break
		}
		if c.noYaku || c.furiten || c.waits.AllCount() == 0 {
			continue
		}
		alternatives = append(alternatives, fmt.Sprintf("%s %d枚", tileName(c.discard, c.red), c.waits.AllCount()))
	}
	if len(alternatives) > 0 {
		a.Other = "备选  " + strings.Join(alternatives, "  ·  ")
	}
	switch {
	case best.furiten:
		a.Note = "振听 · 请留意自摸机会"
	case best.noYaku:
		a.Note = "副露无役风险 · 留意役种"
	case best.partWait:
		a.Note = "片听 · 部分待牌无役"
	case best.orphans:
		a.Note = "国士无双方向"
	case best.point > 0 && !math.IsInf(best.point, 0) && r.players == 4:
		label := "立直估点"
		if r.p.IsNaki() {
			label = "荣和估点"
		}
		a.Note = fmt.Sprintf("%s  %.0f 点", label, math.Round(best.point/100)*100)
	}
	if len(r.calls) > 0 && best.discard < 0 && !r.p.IsRiichi {
		a.Other = r.callHint(best.shanten)
	}
	a.Defense = r.defense()
	return a
}

func (r *round) defense() string {
	if r.me < 0 || r.p.IsRiichi {
		return ""
	}
	var threats []string
	var worst [34]float64
	var unsafe [34]bool
	for i, other := range r.rivals {
		if !other.ready || i == r.me {
			continue
		}
		seat := 27 + (i-r.dealer+r.players)%r.players
		threats = append(threats, util.MahjongZH[seat])
		rates := util.CalculateRiskTiles34(min(max(other.turns, 1), util.MaxTurns), other.safe[:],
			r.p.LeftTiles34, r.p.DoraTiles, r.p.RoundWindTile, seat)
		for t, risk := range rates {
			worst[t] = max(worst[t], risk)
			unsafe[t] = unsafe[t] || !other.safe[t]
		}
	}
	if len(threats) == 0 {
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
		if unsafe[a] != unsafe[b] {
			return !unsafe[a]
		}
		return worst[a] < worst[b]
	})
	msg := strings.Join(threats, "、") + "家立直"
	if len(hand) == 0 {
		return msg
	}
	if unsafe[hand[0]] {
		return msg + " · 较低风险 " + tileName(hand[0], r.onlyRed(hand[0]))
	}
	var safe []string
	for _, t := range hand {
		if unsafe[t] || len(safe) == 3 {
			break
		}
		safe = append(safe, tileName(t, r.onlyRed(t)))
	}
	return msg + " · 现物 " + strings.Join(safe, " ")
}

// Run the upstream meld search only for a real chi/pon prompt. Intersect
// its suggestions with the exact combinations offered by the game.
func (r *round) callHint(current int) string {
	if current == 0 {
		return "已听牌 · 留意鸣牌后役种"
	}
	called, red := tile(r.offered)
	if called < 0 {
		return ""
	}
	allowed := map[[2]int]string{}
	allowChi := false
	for _, choice := range r.calls {
		left, right, ok := strings.Cut(choice, "|")
		if !ok {
			continue
		}
		a, ra := tile(left)
		b, rb := tile(right)
		if a < 0 || b < 0 {
			continue
		}
		key := [2]int{min(a, b), max(a, b)}
		if a == b && a == called {
			allowed[key] = "碰 " + tileName(called, red)
		} else if a != b && r.players == 4 {
			allowChi = true
			allowed[key] = "用" + tileName(a, ra) + tileName(b, rb) + "吃"
		}
	}
	if len(allowed) == 0 {
		return ""
	}
	n, options, _ := util.CalculateMeld(r.p, called, red, allowChi)
	if n >= current {
		return "吃碰后向听数不减"
	}
	for _, opt := range options {
		pair := opt.OpenTiles
		if len(pair) != 2 {
			continue
		}
		name, ok := allowed[[2]int{pair[0], pair[1]}]
		if !ok || opt.Result13.Waits.AllCount() == 0 {
			continue
		}
		if n == 0 && opt.Result13.DamaWaits.AllCount() == 0 {
			continue
		}
		return name + " → 打 " + tileName(opt.DiscardTile, r.onlyRed(opt.DiscardTile)) + " · " + shantenName(n)
	}
	return "吃碰前请确认役种与进张"
}
