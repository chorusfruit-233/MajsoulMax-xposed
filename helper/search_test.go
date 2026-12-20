package main

import (
	"math"
	"math/bits"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/EndlessCheng/mahjong-helper/util"
)

// Independent, deliberately slow enumeration. Start with a discard, then
// draw (including duplicates), then try every second discard. Recompute
// the whole hand. No symmetry reduction, mask pruning or shared profiles.
func bruteForce(r round, x int) (int, float64) {
	tiles := [34]int(r.p.HandTiles34)
	left := [34]int(r.p.LeftTiles34)
	if x >= 0 {
		tiles[x]--
	}
	first := newHand(tiles[:], len(r.p.Melds)).solve()
	n := util.CountOfTiles34(left[:])
	all, advance, gain := 0, 0, 0.
	for t, w := range left {
		if w == 0 {
			continue
		}
		left[t]--
		tiles[t]++
		best, bestValue := 0, 0.
		improved := first.mask()>>t&1 == 1
		for z, num := range tiles {
			if num == 0 {
				continue
			}
			tiles[z]--
			next := newHand(tiles[:], len(r.p.Melds)).solve()
			tiles[z]++
			if next.shanten() != first.shanten()-int(first.mask()>>t&1) {
				continue
			}
			live := 0
			for u, k := range left {
				if next.mask()>>u&1 == 1 {
					live += k
				}
			}
			value := float64(live)
			if next.shanten() == 0 {
				var discards uint64 = 1 << z
				if x >= 0 {
					discards |= 1 << x
				}
				tiles[t]--
				value = float64(r.winQuality(r.scorer(tiles[:]), next.mask(), z, t, next.mask()&discards != 0)) / 10
				tiles[t]++
			}
			best = max(best, live)
			bestValue = max(bestValue, value)
		}
		if improved {
			all += w * (n - 1)
			advance += w
			gain += float64(w) * bestValue
		} else {
			all += w * best
		}
		tiles[t]--
		left[t]++
	}
	return int(math.Round(1000 * float64(all) / float64(n*(n-1)))), 0.25*float64(advance) + 0.75*(float64(all)+gain)/float64(n-1)
}

func TestLookaheadMatchesEnumeration(t *testing.T) {
	cases := 32
	if os.Getenv("EXTENDED_MAHJONG_TESTS") == "1" {
		cases = 1024
	}
	rs := deals(cases)
	for _, hand := range []string{"2357m7789p469s157z", "66z456p678s55z34m7z", "123p56s12345m#456s", "19m19p19s112345z3p"} {
		rs = append(rs, round{p: util.MustParseHumanTilesWithMelds(hand), players: 4})
	}
	for i := range rs {
		r := &rs[i]
		for tile, n := range r.p.LeftTiles34 {
			// Simulate depleted tiles, including a nearly empty suit.
			r.p.LeftTiles34[tile] = min(n, (tile+2*i)%5)
			if tile%7 == i%7 {
				r.forbidden[tile] = true
			}
		}
		for _, c := range r.candidates(&danger{}, new([14]candidate)) {
			if c.progress == 0 {
				continue
			}
			want, score := bruteForce(*r, c.discard)
			if c.progress != want || math.Abs(c.score-score) > 1e-9 {
				t.Fatalf("case %d discard %d: got %d/%f want %d/%f", i, c.discard, c.progress, c.score, want, score)
			}
		}
	}
}

func TestWaitLegality(t *testing.T) {
	for _, test := range []struct{ hand, note, waits string }{
		{"19m19p19s1234567z", "国士无双方向", "红中"},
		{"119m19p19s123456z", "国士无双方向", "红中×4"},
		{"23m456p678s55s#234p", "片听", "四万×4"},
		{"23m456p678s55z#123p", "无役", "一万"},
	} {
		a := practice(test.hand)
		if !strings.Contains(a.Note, test.note) || !strings.Contains(a.Waits, test.waits) {
			t.Errorf("%s: %+v", test.hand, a)
		}
	}
}

func TestDepletedWaitStillCausesFuriten(t *testing.T) {
	var r round
	step(t, &r, start(waitingHand, 1))
	r.p.LeftTiles34[1] = 0
	r.p.DiscardTiles = []int{1}
	a := r.analyze()
	if a.Waits != "五万×4" || !strings.Contains(a.Note, "振听") {
		t.Fatal(a)
	}
}

func TestDecisionIsPure(t *testing.T) {
	for _, r := range deals(30) {
		h, l := slices.Clone(r.p.HandTiles34), slices.Clone(r.p.LeftTiles34)
		result := r.analyze()
		if result != r.analyze() || !slices.Equal(h, r.p.HandTiles34) || !slices.Equal(l, r.p.LeftTiles34) || len(r.p.DiscardTiles) != 0 {
			t.Fatalf("analysis changed input or was unstable: %+v", result)
		}
	}
}

func TestFourCopiesCannotWaitForFifth(t *testing.T) {
	for t0 := 0; t0 < 34; t0++ {
		var tiles [34]int
		tiles[t0] = 4
		got := newHand(tiles[:], 3).solve()
		if got.shanten() != 1 || got.mask()>>t0&1 != 0 || bits.OnesCount64(got.mask()) == 0 {
			t.Fatalf("tile %d: %x", t0, got)
		}
	}
}

func TestFlexibleHandBeatsHighestImmediateCount(t *testing.T) {
	var r round
	step(t, &r, start("2357m7789p469s157z", 0))
	choices := r.candidates(&danger{}, new([14]candidate))
	best := choices[0]
	if best.count != 27 || best.progress != 481 || best.discard == 15 {
		t.Fatalf("lost improvement path: %+v", best)
	}
	for _, c := range choices {
		if c.discard == 15 {
			if c.count != 28 || c.progress != 451 {
				t.Fatalf("seven pin: %+v", c)
			}
			return
		}
	}
	t.Fatal("missing alternative")
}

func TestEndgameAndLockedRiichi(t *testing.T) {
	var r round
	a := start("12345678m246p568s", 0)
	a.Left = new(4)
	if got := step(t, &r, a); strings.Contains(got.Note, "两摸") {
		t.Fatal(got)
	}
	a = start(waitingHand+"7z", 0)
	a.Left = new(3)
	if got := step(t, &r, a); strings.HasPrefix(got.Note, "立直估点") {
		t.Fatal(got)
	}
	r.p.IsRiichi = true
	if got := r.analyze(); got.Heading != "摸切 红中" || !strings.Contains(got.Note, "立直估点") {
		t.Fatal(got)
	}
}

func TestMultiRiichiRespectsCommonSafeTiles(t *testing.T) {
	var r round
	step(t, &r, start("2357m7789p469s157z", 0))
	for seat := 1; seat <= 2; seat++ {
		rival := &r.rivals[seat]
		rival.ready = true
		rival.turns = 9
		rival.safe[seat-1] = true
		rival.safe[6] = true
	}
	a := r.analyze()
	if a.Heading != "打 七万" || a.Defense != "南、西家立直 · 现物 七万" || !strings.Contains(a.Note, "防守") {
		t.Fatal(a)
	}
	r.forbidden[6] = true
	if got := r.analyze(); got.Heading == "打 七万" || strings.Contains(got.Defense, "现物") {
		t.Fatal(got)
	}
}

func TestCallLegalityAndRedFives(t *testing.T) {
	var r round
	step(t, &r, start("03456m123s456p55z", 1))
	step(t, &r, action{Name: "discard", Seat: 0, Tile: "2m"})
	sim, name := r.tryCall("3m|4m")
	if name == "" || !sim.forbidden[1] || !sim.forbidden[4] || sim.forbidden[5] {
		t.Fatal("kuikae", sim.forbidden)
	}
	r.offeredBy = 3
	if _, name := r.tryCall("3m|4m"); name != "" {
		t.Fatal("wrong chi seat", name)
	}
	r.offeredBy = 0
	r.offered = "5m"
	if _, name := r.tryCall("5m|5m"); name != "" {
		t.Fatal("nonexistent regular fives", name)
	}
	sim, name = r.tryCall("0m|5m")
	if name == "" || sim.red[0] != 0 || sim.p.CountDora() != 1 || sim.p.HandTiles34[4] != 0 || !sim.forbidden[4] {
		t.Fatal("red pon", name)
	}
	if r.red[0] != 1 || len(r.p.Melds) != 0 || r.p.HandTiles34[4] != 2 {
		t.Fatal("simulation changed live hand")
	}
}

func TestOpenShapeWithoutYakuNeedsDiscard(t *testing.T) {
	a := practice("123m456p678s55z#123p")
	if !strings.HasPrefix(a.Heading, "打 ") {
		t.Fatal(a)
	}
}

func TestPreferOrdinaryFive(t *testing.T) {
	var r round
	step(t, &r, start("05m123456p456s777z", 0))
	for _, c := range r.candidates(&danger{}, new([14]candidate)) {
		if c.discard == 4 {
			if c.red || c.dora != 1 {
				t.Fatal(c)
			}
			return
		}
	}
	t.Fatal("missing five")
}

func TestPickerNotation(t *testing.T) {
	for _, hand := range []string{"1m2m3m4p0p6p6s7s8s5z5z3m4m7z", "123m 406p 678s 55z 34m 7z", "123M406P678S55Z34M7Z"} {
		if got := practice(hand); got.Heading != "打 红中" || got.Waits != "二万×3  五万×4" {
			t.Fatal(hand, got)
		}
	}
	for _, hand := range []string{"123m406p678s55z34m7z6", "123m406p678s55z34m0z", "123m406p678s55z34m8z", "123m406p678s55z34m7zZ", "123m406p678s55z34m7z!"} {
		if got := practice(hand); !got.Invalid {
			t.Fatal(hand, got)
		}
	}
}
