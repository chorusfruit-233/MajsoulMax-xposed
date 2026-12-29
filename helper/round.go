package main

import (
	"slices"
	"time"

	"github.com/EndlessCheng/mahjong-helper/util"
	"github.com/EndlessCheng/mahjong-helper/util/model"
)

// Only fields projected by panel.lua are consumed here. Seats are relative
// to the table, never account numbers.
type action struct {
	Name                              string
	Step                              int
	Numbered                          bool // distinguishes an explicit zero from an omitted step
	Since                             *int // first action requested by the game during a resync
	Hand                              string
	Players, Dealer, Wind, Seat, Mode int
	Left                              *int // zero is the last draw, nil means the count was omitted
	Self, Reach                       *int
	Tile                              string
	Tiles, Doras, Forbidden, Calls    []string
	Froms                             []int
	Riichi, Furiten, Ron, Tsumo       bool
	LowScore, NoRiichi, CanNorth      bool
	RiichiTiles                       []string
	Scores                            []int
	Honba, Kyotaku                    int
	Tsumogiri, CanKan, CanAbort       bool
	Actions                           []action
	Snapshot                          *tableSnapshot
}

type opponent struct {
	turns int
	ready bool
	safe  [34]bool
}

type round struct {
	firstDeadline       time.Time // only set on a live analysis snapshot
	neural              bool      // chosen per analysis, never part of a restored hand
	origin              []string  // tiles at the accepted deal or snapshot, until the next boundary
	history             []action  // decisions since a verified start
	recovery            *recovery
	unsequenced         []action // latest cursorless sync, for duplicate replies
	step                int
	zeroStep            bool // step 0 is confirmed by a header or request for step 1
	last                actionKey
	p                   *model.PlayerInfo
	me, players, dealer int
	nextSeat            int // seat drawing the next tile, including a replacement draw
	rivals              [4]opponent
	red                 [3]int // concealed only, unlike model.PlayerInfo.NumRedFives
	indicators          []int
	forbidden           [34]bool
	drawn, offered      string
	offeredBy           int
	calls               []string
	furiten, ron, tsumo bool
	preview, lowScore   bool
	noRiichi, canNorth  bool
	riichiTiles         []string
	wallKnown           bool
	status              advice
}

var outOfSync = advice{Heading: "等待重新同步", Note: "手牌还不完整。保持面板开启，收到快照、完整回放或下一局发牌后自动恢复。", Idle: true}
var waiting = advice{Heading: "等待开局", Note: "识别到手牌后自动分析。拖动标题可移动面板。", Idle: true}

func (r *round) receive(a action) advice {
	r.update(a)
	return r.current(nil)
}

// Consume every event, even if newer events make its advice obsolete.
func (r *round) update(a action) {
	switch a.Name {
	case "restore":
		r.rebuild(a)
	case "missing":
		r.missing()
	case "recovering":
		r.pause()
		if r.recovery != nil {
			r.recovery.cursor(a)
		}
	case "resume":
		if r.recovery != nil {
			r.catchUp(a)
		}
	default:
		switch a.Name {
		case "draw", "discard", "meld", "north", "kan", "reach":
			// A live packet can overtake the resync response. Never
			// invalidate the last good hand by applying it across a gap.
			if r.recovery != nil || r.anchored() && a.Step > r.step+1 {
				r.catchUp(action{Actions: []action{a}})
				return
			}
			if r.p != nil {
				next := r.candidate()
				next.apply(a)
				if next.p != nil {
					*r = next
				} else {
					r.missing()
				}
				return
			}
		}
		r.apply(a)
	}
}

func (r *round) current(plan *search) advice {
	if r.p == nil {
		if r.status.Heading == "" {
			return waiting
		}
		status := r.status
		if q := r.recovery; q != nil && !q.missing {
			if q.through > q.base.step || len(q.rows) > 0 {
				status.Note = "中间缺少牌局动作。已保留手牌，等游戏补齐后自动继续。"
			} else {
				status.Note = "已保留上一次确认的手牌，正在等游戏核对进度。"
			}
		}
		return status
	}
	return r.analyzeWith(plan)
}

func (r *round) apply(a action) {
	switch a.Name {
	case "reset", "sync":
		*r = round{status: waiting}
		if a.Name == "sync" {
			r.status = outOfSync
		}
		return
	case "end":
		*r = round{status: advice{Heading: "本局结束", Note: "等待下一局发牌", Idle: true}}
		return
	case "unsupported":
		*r = round{status: advice{Heading: "特殊玩法", Note: "仅分析标准日麻对局。", Idle: true}}
		return
	case "start":
		*r = round{step: a.Step, zeroStep: a.Numbered && a.Step == 0, last: actionKey{name: "start", seat: a.Dealer}}
		if !r.start(a) {
			*r = round{status: outOfSync}
		} else if len(a.Scores) == r.players && len(a.Doras) == 1 {
			r.history = []action{a}
		}
		return
	}
	if r.p == nil {
		return
	}
	if a.Step > 0 && a.Step <= r.step {
		return
	}
	key := actionKey{a.Name, a.Seat, a.Tile}
	// Some clients report both the outer parse and the inner merge. With
	// no sequence number, only collapse an unambiguous adjacent duplicate.
	if a.Step == 0 && key == r.last && (a.Name == "discard" || a.Name == "meld" ||
		a.Name == "draw" && a.Left != nil && *a.Left == r.p.LeftDrawTilesCount) {
		return
	}
	if !r.advance(a) {
		*r = round{status: outOfSync}
		return
	}
	r.unsequenced = nil
	if a.Name != "reach" {
		r.last = key
	}
	if a.Step > 0 {
		r.step = a.Step
	} else if r.anchored() {
		// Missing ActionPrototype on an otherwise normal live action.
		r.step++
	}
	if len(r.history) >= 256 {
		r.history = nil
	} else if r.history != nil {
		if a.Name == "draw" && a.Seat != r.me {
			a.Tile = ""
		}
		r.history = append(r.history, a)
	}
}

type actionKey struct {
	name string
	seat int
	tile string
}

func (r *round) initTable(a action) bool {
	if (a.Players != 3 && a.Players != 4) || a.Dealer < 0 || a.Dealer >= a.Players ||
		a.Wind < 0 || a.Wind > 3 {
		return false
	}
	r.players, r.dealer, r.me = a.Players, a.Dealer, -1
	r.origin = a.Tiles
	r.p = model.NewSimplePlayerInfo(make([]int, 34), nil)
	r.p.RoundWindTile = 27 + a.Wind
	r.nextSeat = (r.dealer + 1) % r.players
	r.setWall(a.Left, openingWall(r.players))
	if r.players == 3 {
		for t := 1; t < 8; t++ {
			r.p.LeftTiles34[t] = 0
		}
	}
	return r.identify(a.Self)
}

func (r *round) start(a action) bool {
	if (len(a.Tiles) != 13 && len(a.Tiles) != 14) || !r.initTable(a) {
		return false
	}
	if len(a.Tiles) == 14 {
		if !r.identify(&a.Dealer) {
			return false
		}
	}
	for _, s := range a.Tiles {
		if !r.draw(s) {
			return false
		}
	}
	r.tsumo, r.furiten = a.Tsumo, a.Furiten
	r.canNorth = a.CanNorth && len(a.Tiles) == 14
	r.lowScore, r.noRiichi, r.riichiTiles = a.LowScore, a.NoRiichi, a.RiichiTiles
	return r.doras(a.Doras)
}

// Subtract the dead wall, the starting hands and the dealer's first draw.
// Use this only for practice or when the client omits the opening count.
func openingWall(players int) int {
	tiles := 136
	if players == 3 {
		tiles -= 7 * 4
	}
	return tiles - 14 - 13*players - 1
}

func (r *round) setWall(reported *int, fallback int) {
	left := fallback
	if reported != nil {
		left = *reported
	}
	r.p.LeftDrawTilesCount = max(0, min(left, openingWall(r.players)))
	r.wallKnown = true
}

// Count draws including our own next draw. Until we know the local seat,
// only complete rotations can be guaranteed.
func (r *round) drawDistance() int {
	if r.me < 0 {
		return r.players
	}
	return 1 + (r.me-r.nextSeat+r.players)%r.players
}

func (r *round) remainingDraws() int {
	if r.players != 3 && r.players != 4 {
		return 0
	}
	left := r.p.LeftDrawTilesCount
	if !r.wallKnown {
		left = openingWall(r.players)
	}
	after := left - r.drawDistance()
	if after < 0 {
		return 0
	}
	return 1 + after/r.players
}

func (r *round) identify(seat *int) bool {
	if seat == nil {
		return true
	}
	if *seat < 0 || *seat >= r.players || (r.me != -1 && r.me != *seat) {
		return false
	}
	r.me = *seat
	r.p.SelfWindTile = 27 + (r.me-r.dealer+r.players)%r.players
	r.p.IsParent = r.me == r.dealer
	return true
}

func (r *round) expose(t int) bool {
	if t < 0 || r.p.LeftTiles34[t] == 0 {
		return false
	}
	r.p.LeftTiles34[t]--
	return true
}

func (r *round) doras(values []string) bool {
	if len(values) > 5 {
		return false
	}
	for i, v := range values {
		t, _ := tile(v)
		if i < len(r.indicators) {
			if t != r.indicators[i] {
				return false
			}
			continue
		}
		if !r.expose(t) {
			return false
		}
		r.indicators = append(r.indicators, t)
		r.p.DoraTiles = append(r.p.DoraTiles, model.DoraTile(t, r.players == 3))
	}
	return true
}

func (r *round) draw(s string) bool {
	t, red := tile(s)
	if !r.expose(t) {
		return false
	}
	r.p.HandTiles34[t]++
	if red {
		r.red[t/9]++
		r.p.NumRedFives[t/9]++
	}
	r.drawn = s
	return true
}

// Moving a concealed tile into a meld or the river does not expose another
// copy. A red five in a meld still counts towards the player's dora.
func (r *round) remove(t int, red, discard bool) bool {
	if t < 0 || r.p.HandTiles34[t] == 0 {
		return false
	}
	if red {
		if r.red[t/9] == 0 {
			return false
		}
		r.red[t/9]--
		if discard {
			r.p.NumRedFives[t/9]--
		}
	} else if t < 27 && t%9 == 4 && r.red[t/9] == r.p.HandTiles34[t] {
		return false
	}
	r.p.HandTiles34[t]--
	return true
}

func (r *round) markReady(seat int) bool {
	if seat < 0 || seat >= r.players {
		return false
	}
	if seat == r.me {
		r.p.IsRiichi = true
	} else {
		r.rivals[seat].ready = true
	}
	return true
}

func (r *round) advance(a action) bool {
	if a.Seat < 0 || a.Seat >= r.players || !r.identify(a.Self) || !r.doras(a.Doras) {
		return false
	}
	if a.Reach != nil && !r.markReady(*a.Reach) {
		return false
	}
	r.ron, r.tsumo = a.Ron, a.Tsumo
	r.offered, r.calls = "", nil
	if a.Name == "reach" {
		return r.markReady(a.Seat)
	}
	// Riichi announcements above leave the turn order unchanged. After a
	// chi/pon, play continues from the caller. Kan and North draw again.
	r.nextSeat = (a.Seat + 1) % r.players
	if a.Name == "kan" || a.Name == "north" || a.Name == "meld" && a.Mode == 2 {
		r.nextSeat = a.Seat
	}
	r.forbidden = [34]bool{}
	r.noRiichi, r.riichiTiles, r.canNorth = false, nil, false
	r.furiten = a.Furiten
	mine := a.Seat == r.me
	switch a.Name {
	case "draw":
		r.setWall(a.Left, r.p.LeftDrawTilesCount-1)
		// In standard live games only our own draw includes a tile. This
		// also recovers the seat on reconnect if the login was missed.
		if r.me < 0 && a.Tile != "" {
			mine = r.identify(&a.Seat)
		}
		if mine && !r.draw(a.Tile) {
			return false
		}
		if mine {
			r.canNorth = a.CanNorth
			r.noRiichi, r.riichiTiles = a.NoRiichi, a.RiichiTiles
		}
	case "discard":
		t, red := tile(a.Tile)
		if t < 0 {
			return false
		}
		if mine {
			if !r.remove(t, red, true) {
				return false
			}
			r.p.DiscardTiles = append(r.p.DiscardTiles, t)
		} else {
			if !r.expose(t) {
				return false
			}
			r.rivals[a.Seat].turns++
			r.offered, r.calls, r.offeredBy = a.Tile, a.Calls, a.Seat
		}
		if a.Riichi && !r.markReady(a.Seat) {
			return false
		}
		for i := range r.rivals {
			if i == a.Seat || r.rivals[i].ready {
				r.rivals[i].safe[t] = true
			}
		}
	case "meld":
		if !r.meld(a, mine) {
			return false
		}
		if mine {
			for _, s := range a.Forbidden {
				t, _ := tile(s)
				if t >= 0 {
					r.forbidden[t] = true
				}
			}
		}
	case "kan":
		if !r.kan(a, mine) {
			return false
		}
	case "north":
		if r.players != 3 {
			return false
		}
		if mine {
			if !r.remove(30, false, false) {
				return false
			}
			r.p.NukiDoraNum++
		} else if !r.expose(30) {
			return false
		}
	default:
		return false
	}
	n := util.CountOfTiles34(r.p.HandTiles34) + 3*len(r.p.Melds)
	expected := 13
	if mine && (a.Name == "draw" || (a.Name == "meld" && a.Mode != 2)) {
		expected = 14
	}
	return n == expected && len(r.p.Melds) <= 4
}

func validMeld(ts []int, chi bool) bool {
	if chi {
		return len(ts) == 3 && ts[0] < 27 && ts[0]/9 == ts[2]/9 && ts[1] == ts[0]+1 && ts[2] == ts[0]+2
	}
	return (len(ts) == 3 || len(ts) == 4) && ts[0] == ts[len(ts)-1]
}

// The claimed tile was already counted when it was discarded. For an
// opponent's meld expose only the tiles that came from their hand.
func (r *round) meld(a action, mine bool) bool {
	if a.Mode < 0 || a.Mode > 2 || len(a.Tiles) != len(a.Froms) ||
		len(a.Tiles) < 3 || len(a.Tiles) > 4 || (a.Mode == 2) != (len(a.Tiles) == 4) {
		return false
	}
	m := model.Meld{MeldType: []int{model.MeldTypeChi, model.MeldTypePon, model.MeldTypeMinkan}[a.Mode], CalledTile: -1}
	for i, s := range a.Tiles {
		t, red := tile(s)
		if t < 0 {
			return false
		}
		m.Tiles = append(m.Tiles, t)
		m.ContainRedFive = m.ContainRedFive || red
		if a.Froms[i] == a.Seat {
			if mine {
				if !r.remove(t, red, false) {
					return false
				}
			} else if !r.expose(t) {
				return false
			}
			m.SelfTiles = append(m.SelfTiles, t)
		} else {
			if m.CalledTile != -1 || a.Froms[i] < 0 || a.Froms[i] >= r.players {
				return false
			}
			m.CalledTile, m.RedFiveFromOthers = t, red
			if mine && red {
				r.p.NumRedFives[t/9]++
			}
		}
	}
	slices.Sort(m.Tiles)
	if m.CalledTile < 0 || !validMeld(m.Tiles, a.Mode == 0) {
		return false
	}
	if mine {
		r.p.Melds = append(r.p.Melds, m)
	}
	return true
}

func (r *round) kan(a action, mine bool) bool {
	t, red := tile(a.Tile)
	if t < 0 {
		return false
	}
	switch a.Mode {
	case 2: // Upgrade an existing pon; only the fourth tile is new.
		if !mine {
			return r.expose(t)
		}
		for i, m := range r.p.Melds {
			if m.MeldType == model.MeldTypePon && m.CalledTile == t {
				red = red || r.onlyRed(t)
				if !r.remove(t, red, false) {
					return false
				}
				m.MeldType = model.MeldTypeKakan
				m.Tiles = append(m.Tiles, t)
				m.SelfTiles = append(m.SelfTiles, t)
				m.ContainRedFive = m.ContainRedFive || red
				r.p.Melds[i] = m
				return true
			}
		}
		return false
	case 3:
		m := model.Meld{MeldType: model.MeldTypeAnkan, Tiles: []int{t, t, t, t}}
		for range 4 {
			if mine {
				red = r.onlyRed(t)
				if !r.remove(t, red, false) {
					return false
				}
				m.ContainRedFive = m.ContainRedFive || red
			} else if !r.expose(t) {
				return false
			}
		}
		if mine {
			r.p.Melds = append(r.p.Melds, m)
		}
		return true
	}
	return false
}

func (r *round) onlyRed(t int) bool {
	return t < 27 && t%9 == 4 && r.red[t/9] > 0 && r.red[t/9] == r.p.HandTiles34[t]
}
