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
                        depth = depth, ticket = if (depth == 10) 0 else ticket,
                    )).toByteArray()
                }
            }
        }, { clock })
        val result = budget.finish(first, 80_000_000L) { true }
        assertTrue(clock <= 80_000_000L)
        assertTrue(released || result?.depth == 10)
        return result
    }

    @Test fun measuredSpeedControlsHorizon() {
        assertEquals(10, device(1)?.depth)
        assertEquals(5, device(12)?.depth)
        assertEquals(3, device(22)?.depth)
        assertNull(device(41))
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
