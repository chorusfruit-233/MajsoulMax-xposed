package main

import (
	"encoding/json"
	"strings"

	"github.com/EndlessCheng/mahjong-helper/util"
)

// Only the initial response needs a replay. The model runs independently
// of the sliced Go search and only in the app's own process or the game.
type mortalInput struct {
	Players   int      `json:"players"`
	Replay    string   `json:"replay"`
	Labels    []string `json:"labels"`
	Reach     [37]bool `json:"reach"`
	Indicator string   `json:"indicator,omitempty"`
}

func mjTile(s string) string {
	t, red := tile(s)
	switch {
	case t < 0:
		return "?"
	case red:
		return "5" + s[1:] + "r"
	case t >= 27:
		return string("ESWNPFC"[t-27])
	}
	return s
}

type mjEvent map[string]any

// Reconstruct mjai from events accepted by the same state machine used
// for reconnects. A snapshot alone cannot reconstruct discard order.
func (r *round) replay() []mjEvent {
	first := r.history[0]
	hands := make([][13]string, r.players)
	for i := range hands {
		for j := range hands[i] {
			hands[i][j] = "?"
			if i == r.me {
				hands[i][j] = mjTile(first.Tiles[j])
			}
		}
	}
	draw := "?"
	if first.Dealer == r.me {
		if len(first.Tiles) != 14 {
			return nil
		}
		draw = mjTile(first.Tiles[13])
	}
	events := []mjEvent{
		{"type": "start_kyoku", "bakaze": string("ESWN"[first.Wind]), "kyoku": first.Dealer + 1,
			"oya": first.Dealer, "honba": first.Honba, "kyotaku": first.Kyotaku,
			"scores": first.Scores, "tehais": hands, "dora_marker": mjTile(first.Doras[0])},
		{"type": "tsumo", "actor": first.Dealer, "pai": draw},
	}
	markers, declaring := 1, -1
	var pons [4][34][]string
	for _, a := range r.history[1:] {
		if declaring >= 0 && (a.Name == "draw" || a.Name == "meld" || a.Name == "reach") {
			events = append(events, mjEvent{"type": "reach_accepted", "actor": declaring})
			declaring = -1
		}
		for markers < len(a.Doras) {
			events = append(events, mjEvent{"type": "dora", "dora_marker": mjTile(a.Doras[markers])})
			markers++
		}
		e := mjEvent{"actor": a.Seat}
		switch a.Name {
		case "reach":
			continue
		case "draw":
			e["type"], e["pai"] = "tsumo", "?"
			if a.Seat == r.me {
				e["pai"] = mjTile(a.Tile)
			}
		case "north":
			e["type"], e["pai"] = "nukidora", "N"
		case "discard":
			if a.Riichi {
				declaring = a.Seat
				events = append(events, mjEvent{"type": "reach", "actor": declaring})
			}
			e["type"], e["pai"], e["tsumogiri"] = "dahai", mjTile(a.Tile), a.Tsumogiri
		case "meld":
			if r.players == 3 && a.Mode == 0 {
				return nil
			}
			e["type"] = []string{"chi", "pon", "daiminkan"}[a.Mode]
			var used []string
			for i, s := range a.Tiles {
				if a.Froms[i] == a.Seat {
					used = append(used, mjTile(s))
				} else {
					e["target"], e["pai"] = a.Froms[i], mjTile(s)
				}
			}
			e["consumed"] = used
			if a.Mode == 1 {
				t, _ := tile(a.Tiles[0])
				for _, s := range a.Tiles {
					pons[a.Seat][t] = append(pons[a.Seat][t], mjTile(s))
				}
			}
		case "kan":
			t, _ := tile(a.Tile)
			normal := mjTile(util.Mahjong[t])
			isFive := t < 27 && t%9 == 4
			if a.Mode == 3 {
				used := [4]string{normal, normal, normal, normal}
				if isFive {
					used[3] += "r"
				}
				e["type"], e["consumed"] = "ankan", used
			} else {
				used := pons[a.Seat][t]
				if len(used) != 3 {
					return nil
				}
				if isFive && !strings.Contains(strings.Join(used, ""), "r") {
					normal += "r"
				}
				e["type"], e["pai"], e["consumed"] = "kakan", normal, used
			}
		default:
			return nil
		}
		events = append(events, e)
	}
	return events
}

func (r *round) mortalInput() *mortalInput {
	if r.players != 4 && r.players != 3 || r.me < 0 || len(r.history) == 0 {
		return nil
	}
	last := r.history[len(r.history)-1]
	discard := util.CountOfTiles34(r.p.HandTiles34)%3 == 2
	winning := r.ron || r.tsumo
	// Both encoders share one action for ron and tsumo. The client
	// selects S42 or the opt-in sanma win model for these requests.
	if winning && (r.ron == r.tsumo || r.tsumo != discard) {
		return nil
	}
	if r.ron && (r.furiten || last.Seat == r.me || last.Name != "discard" && last.Name != "kan") {
		return nil
	}
	if r.tsumo && last.Name != "start" && (last.Name != "draw" || last.Seat != r.me) {
		return nil
	}
	north := r.players == 3 && r.canNorth && r.p.HandTiles34[30] > 0 && r.p.LeftDrawTilesCount > 0
	if r.p.IsRiichi && !winning && (!north || r.drawn != "4z") {
		return nil
	}
	if !discard && !r.ron && len(r.calls) == 0 && !last.CanKan {
		return nil
	}
	events := r.replay()
	if len(events) == 0 {
		return nil
	}
	raw, err := json.Marshal(mjEvent{"seat": r.me, "hand": r.p.HandTiles34, "red": r.red, "events": events})
	if err != nil {
		return nil
	}
	// Both layouts end with pon, kan, win, abort and pass. Sanma
	// replaces the three chi positions with a single North action.
	actions := 46
	if r.players == 3 {
		actions = 44
	}
	m := &mortalInput{Replay: string(raw), Players: r.players, Labels: make([]string, actions)}
	// Intersect libriichi's legal mask with the game's operation list. Do
	// not turn an action index into a button or a command to the client.
	if r.ron {
		m.Labels[actions-3] = "荣和"
	} else if r.tsumo {
		m.Labels[actions-3] = "自摸"
	}
	if discard {
		drawn, drawnRed := tile(r.drawn)
		for i := range 37 {
			t, red := i, i >= 34
			if red {
				t = (i-34)*9 + 4
			}
			if r.p.IsRiichi && (t != drawn || red != drawnRed) {
				continue
			}
			if r.p.HandTiles34[t] == 0 || r.forbidden[t] || red && r.red[t/9] == 0 || !red && r.onlyRed(t) {
				continue
			}
			m.Labels[i] = "打 " + tileName(t, red)
			if !r.p.IsRiichi && r.riichiBlock(&candidate{discard: t, red: red}) == "" {
				m.Reach[i] = true
				m.Labels[37] = "立直"
			}
		}
		if north {
			m.Labels[38] = "拔北"
		}
		if last.CanAbort {
			m.Labels[actions-2] = "九种九牌"
		}
	} else {
		m.Labels[actions-1] = "跳过"
		called, _ := tile(r.offered)
		for _, choice := range r.calls {
			_, name := r.tryCall(choice)
			if name == "" {
				continue
			}
			a, b, _ := strings.Cut(choice, "|")
			x, _ := tile(a)
			y, _ := tile(b)
			index := actions - 5
			if x != y {
				if r.players == 3 {
					continue
				}
				index = 38 + called - min(called, x, y)
			}
			m.Labels[index] = name
		}
	}
	if last.CanKan {
		m.Labels[actions-4] = "杠"
	}
	return m
}

// Offline practice has no wall. Use one available honor as the example
// indicator and disclose it with the model result, never on a live hand.
func (r *round) practiceMortal() *mortalInput {
	a := action{Name: "start", Scores: []int{25000, 25000, 25000, 25000}}
	if r.players == 3 {
		a.Scores = []int{35000, 35000, 35000}
	}
	for t, n := range r.p.HandTiles34 {
		if t >= 27 && n < 4 && len(a.Doras) == 0 {
			a.Doras = []string{util.Mahjong[t]}
		}
		for i := range n {
			s := util.Mahjong[t]
			if t < 27 && t%9 == 4 && i < r.red[t/9] {
				s = "0" + s[1:]
			}
			a.Tiles = append(a.Tiles, s)
		}
	}
	if len(a.Doras) == 0 {
		return nil
	}
	preview := *r
	preview.history = []action{a}
	m := preview.mortalInput()
	if m != nil {
		t, _ := tile(a.Doras[0])
		m.Indicator = tileName(t, false)
	}
	return m
}
