package main

import (
	"slices"

	"github.com/EndlessCheng/mahjong-helper/util/model"
)

// GameSnapshot.hands already excludes tiles in mings. Only the local
// concealed hand and public information are present in the private feed.
type tableSnapshot struct {
	action
	Table []seatSnapshot
}

type seatSnapshot struct {
	River  []string
	Melds  []action
	Count  int
	Riichi bool
}

// Restore in one operation, so no suggestion is generated for a historical
// turn. A complete replay includes legal operations missing from GameSnapshot.
func (r *round) restore(a action) round {
	lost := round{status: outOfSync}
	if len(a.Actions) > 1024 {
		return lost
	}
	var base round
	hasSnapshot := a.Snapshot != nil && base.loadSnapshot(a.Snapshot)
	rows := a.Actions
	if len(rows) > 0 && rows[0].Name == "start" {
		var replay round
		for _, v := range rows {
			replay.update(v)
		}
		if !hasSnapshot || replay.p == nil && replay.status != outOfSync ||
			replay.p != nil && replay.p.LeftDrawTilesCount <= base.p.LeftDrawTilesCount {
			return replay
		}
		return base
	}
	if !hasSnapshot {
		return lost
	}
	// Some replays include the history up to the snapshot. The wall shrinks
	// on every draw. Never draw those tiles again or repeat their discards.
	for i := len(rows) - 1; i >= 0; i-- {
		if d := rows[i]; d.Name == "draw" && d.Left != nil && *d.Left >= base.p.LeftDrawTilesCount {
			rows = rows[i+1:]
			base.step = d.Step
			if *d.Left == base.p.LeftDrawTilesCount && d.Seat == base.me && base.drawn != "" && d.Tile != "" {
				if tileIndex, _ := tile(d.Tile); tileIndex >= 0 && base.p.HandTiles34[tileIndex] > 0 {
					base.drawn, base.canNorth, base.tsumo = d.Tile, d.CanNorth, d.Tsumo
					base.noRiichi, base.riichiTiles = d.NoRiichi, d.RiichiTiles
				}
			}
			break
		}
	}
	for _, v := range rows {
		if base.last.name == "" && base.inSnapshot(a.Snapshot, v) {
			base.step = v.Step
			if v.Name == "kan" || v.Name == "north" || v.Name == "meld" && v.Mode == 2 {
				base.nextSeat = v.Seat
			}
			continue
		}
		base.update(v)
	}
	return base
}

// The action tail may describe the very turn captured by the snapshot.
// Only skip actions already represented by the public table and hand size.
func (r *round) inSnapshot(s *tableSnapshot, v action) bool {
	if v.Seat < 0 || v.Seat >= r.players {
		return false
	}
	p := s.Table[v.Seat]
	if v.Seat == r.me && r.drawn != "" && v.Name != "meld" {
		return false
	}
	switch v.Name {
	case "discard":
		return len(p.River) > 0 && p.River[len(p.River)-1] == v.Tile
	case "north":
		return r.players == 3 && s.Seat == v.Seat && len(p.Melds) > 0 && slices.Equal(p.Melds[len(p.Melds)-1].Tiles, []string{"4z"})
	case "meld", "kan":
		for _, m := range p.Melds {
			if v.Name == "meld" && len(v.Tiles) >= 3 && slices.Equal(v.Tiles, m.Tiles) {
				return true
			}
			if v.Name == "kan" && len(m.Tiles) == 4 {
				t, _ := tile(v.Tile)
				k, _ := tile(m.Tiles[0])
				if t == k {
					return true
				}
			}
		}
	}
	return false
}

func (s *tableSnapshot) localSeat() int {
	if s.Self != nil {
		return *s.Self
	}
	// With a missed login only use an unambiguous concealed tile count.
	seat := -1
	for i, p := range s.Table {
		if p.Count != 0 && p.Count != len(s.Tiles) {
			continue
		}
		n := len(s.Tiles)
		for _, m := range p.Melds {
			if len(m.Tiles) > 1 {
				n += 3
			}
		}
		if n == 13 || n == 14 && i == s.Seat {
			if seat >= 0 {
				return -1
			}
			seat = i
		}
	}
	return seat
}

func (r *round) loadSnapshot(s *tableSnapshot) bool {
	a := s.action
	a.Players = len(s.Table)
	if a.Players != 3 && a.Players != 4 || a.Seat < 0 || a.Seat >= a.Players ||
		a.Left == nil || *a.Left < 0 || *a.Left > openingWall(a.Players) || len(a.Tiles) > 14 {
		return false
	}
	me := s.localSeat()
	a.Self = &me
	if !r.initTable(a) || !r.doras(a.Doras) {
		return false
	}
	for _, t := range a.Tiles {
		if !r.draw(t) {
			return false
		}
	}
	var claimed [4][34]int
	for seat, p := range s.Table {
		if len(p.Melds) > 8 || len(p.River) > 100 {
			return false
		}
		for _, m := range p.Melds {
			if !r.loadMeld(seat, m, &claimed) {
				return false
			}
		}
	}
	for seat, p := range s.Table {
		if p.Riichi {
			r.markReady(seat)
		}
		for _, str := range p.River {
			t, _ := tile(str)
			if t < 0 {
				return false
			}
			// A called tile is already visible in the meld. Some clients
			// retain the source discard in the river even after a call.
			if !r.expose(t) {
				if claimed[seat][t] == 0 {
					return false
				}
				claimed[seat][t]--
			}
			if seat == me {
				r.p.DiscardTiles = append(r.p.DiscardTiles, t)
			} else {
				r.rivals[seat].turns++
				r.rivals[seat].safe[t] = true
			}
		}
		for t, count := range claimed[seat] {
			if count > 0 {
				r.rivals[seat].safe[t] = true
				if seat == me && !slices.Contains(r.p.DiscardTiles, t) {
					r.p.DiscardTiles = append(r.p.DiscardTiles, t)
				}
			}
		}
	}
	n := len(a.Tiles) + 3*len(r.p.Melds)
	if n == 13 {
		r.drawn = ""
	}
	r.nextSeat = (a.Seat + 1) % a.Players
	r.furiten, r.lowScore = a.Furiten, a.LowScore
	return len(r.p.Melds) <= 4 && (n == 13 || n == 14 && a.Seat == me)
}

func (r *round) loadMeld(seat int, a action, claimed *[4][34]int) bool {
	mine := seat == r.me
	if r.players == 3 && len(a.Tiles) == 1 && a.Tiles[0] == "4z" {
		if mine {
			r.p.NukiDoraNum++
		}
		return r.expose(30)
	}
	if len(a.Tiles) < 3 || len(a.Tiles) > 4 || len(a.Froms) != 0 && len(a.Froms) != len(a.Tiles) {
		return false
	}
	m := model.Meld{CalledTile: -1}
	for i, str := range a.Tiles {
		t, red := tile(str)
		if !r.expose(t) {
			return false
		}
		m.Tiles = append(m.Tiles, t)
		if red && mine {
			m.ContainRedFive = true
			r.p.NumRedFives[t/9]++
		}
		if len(a.Froms) != 0 && a.Froms[i] != seat {
			from := a.Froms[i]
			if from < 0 || from >= r.players || m.CalledTile != -1 {
				return false
			}
			claimed[from][t]++
			m.CalledTile, m.RedFiveFromOthers = t, red
		} else {
			m.SelfTiles = append(m.SelfTiles, t)
		}
	}
	slices.Sort(m.Tiles)
	switch {
	case len(m.Tiles) == 4 && validMeld(m.Tiles, false):
		m.MeldType = model.MeldTypeMinkan
		if m.CalledTile == -1 && (a.Mode == 3 || len(a.Froms) == 4) {
			m.MeldType = model.MeldTypeAnkan
		}
	case validMeld(m.Tiles, true):
		m.MeldType = model.MeldTypeChi
	case validMeld(m.Tiles, false):
		m.MeldType = model.MeldTypePon
		m.CalledTile = m.Tiles[0]
	default:
		return false
	}
	if mine {
		r.p.Melds = append(r.p.Melds, m)
	}
	return true
}
