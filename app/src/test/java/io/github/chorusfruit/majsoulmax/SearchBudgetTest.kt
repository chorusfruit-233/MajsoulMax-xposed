package io.github.chorusfruit.majsoulmax

import kotlinx.serialization.encodeToString
import org.junit.Assert.*
import org.junit.Test

class SearchBudgetTest {
    private val first = Advice("打 八索", ticket = 47L, depth = 2)

    // One clock for all devices. A slower one needs more slices to
    // finish the same work. An unfinished layer must never leak out.
    private fun device(slicesPerLayer: Int): Advice? {
        var clock = 0L
        var calls = 0
        var released = false
        val budget = SearchBudget({ ticket, micros ->
            assertEquals(first.ticket, ticket)
            assertTrue(micros in 0..2000)
            if (micros == 0) {
                released = true
                null
            } else {
                clock += micros * 1000L
                calls++
                if (calls % slicesPerLayer != 0) byteArrayOf() else {
                    val depth = 2 + calls / slicesPerLayer
                    json.encodeToString(first.copy(
                        depth = depth, ticket = if (depth == 18) 0 else ticket,
                    )).toByteArray()
                }
            }
        }, { clock })
        val result = budget.finish(first, 80_000_000L) { true }
        assertTrue(clock <= 80_000_000L)
        assertTrue(released || result?.depth == 18)
        return result
    }

    @Test fun measuredSpeedControlsHorizon() {
        assertEquals(18, device(1)?.depth)
        assertEquals(15, device(3)?.depth)
        assertEquals(5, device(12)?.depth)
        assertEquals(3, device(22)?.depth)
        assertNull(device(41))
    }

    @Test fun widerWallBatchesReplaceOnlyCompleteResults() {
        var clock = 0L
        var call = 0
        var released = false
        val search = SearchBudget({ _, micros ->
            if (micros == 0) {
                released = true
                null
            } else {
                clock += micros * 1000L
                call++
                if (call >= 3) byteArrayOf() else json.encodeToString(
                    first.copy(depth = 17, samples = call * 64)
                ).toByteArray()
            }
        }, { clock })
        val result = checkNotNull(search.finish(first, 7_000_000L) { true })
        assertEquals(17, result.depth)
        assertEquals(128, result.samples)
        assertEquals(0L, result.ticket)
        assertTrue(released)
    }

    @Test fun newEventCancelsWhileIncreasingSamplesAtTheWall() {
        var count = 0
        var released = false
        val search = SearchBudget({ _, micros ->
            if (micros == 0) {
                released = true
                null
            } else {
                count++
                json.encodeToString(first.copy(depth = 17, samples = count * 64)).toByteArray()
            }
        }, { 0L })
        assertNull(search.finish(first, 80_000_000L) { count < 2 })
        assertTrue(released)
    }

    @Test fun newEventCancelsNativeWorkBetweenSlices() {
        var current = true
        val requests = mutableListOf<Int>()
        val search = SearchBudget({ _, micros ->
            requests.add(micros)
            current = false
            json.encodeToString(first.copy(depth = 3)).toByteArray()
        }, { 0L })
        assertNull(search.finish(first, 80_000_000L) { current })
        assertEquals(listOf(2000, 0), requests)
    }

    @Test fun queueTimeAndLateResultCannotExtendDeadline() {
        var clock = 79_500_000L
        val requests = mutableListOf<Int>()
        val search = SearchBudget({ _, micros ->
            requests.add(micros)
            clock += 2_000_000
            json.encodeToString(first.copy(depth = 3)).toByteArray()
        }, { clock })
        assertNull(search.finish(first, 80_000_000L) { true })
        assertEquals(listOf(500, 0), requests)
        requests.clear()
        assertNull(search.finish(first, 80_000_000L) { true })
        assertEquals(listOf(0), requests)
    }
}
