package io.github.chorusfruit.majsoulmax

import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import android.os.Looper
import org.robolectric.Shadows.shadowOf
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class SettingsUiTest {
    @get:Rule val compose = createAndroidComposeRule<MainActivity>()

    @Test fun editWithoutFrameworkAndSaveLocally() {
        val app = compose.activity.application as MaxApp
        compose.waitUntil(15000) {
            shadowOf(Looper.getMainLooper()).idle()
            app.snapshot != null
        }
        compose.onNodeWithText("等待框架连接").assertIsDisplayed()
        compose.onNodeWithText("装扮").performClick()
        compose.onNodeWithText("主角色").performClick()
        compose.onNodeWithText("搜索编号").performTextInput("0125")
        compose.onNodeWithText("20000125").performClick()
        compose.runOnIdle { assertEquals(20000125, app.draft.profile.mainChar) }
        compose.runOnIdle { compose.activity.onBackPressedDispatcher.onBackPressed() }
        compose.onNodeWithText("还有未保存的更改").assertIsDisplayed()
        compose.onNodeWithText("继续编辑").performClick()
        compose.onNodeWithText("保存更改").performClick()
        compose.waitUntil(15000) {
            shadowOf(Looper.getMainLooper()).idle()
            app.snapshot?.config?.profile?.mainChar == 20000125 || app.message.isNotEmpty()
        }
        assertEquals(app.message, 20000125, app.snapshot?.config?.profile?.mainChar)
        assertFalse(app.framework.synced)
        val stored = app.getSharedPreferences(PREFERENCES, 0).getString(SNAPSHOT, null)
        assertEquals(20000125, json.decodeFromString<Snapshot>(checkNotNull(stored)).config.profile.mainChar)
        compose.mainClock.advanceTimeBy(5000) // Allow the save snackbar to leave the window.
        compose.onNodeWithText("牌局").performClick()
        compose.onNodeWithText("消息类型").performScrollTo().assertIsDisplayed().performClick()
        compose.onNodeWithText("座位顺序与规则").performScrollTo().assertIsDisplayed()
        compose.onNodeWithText("设置").performClick()
        compose.onNodeWithText("恢复内置配置").performScrollTo().assertIsDisplayed().performClick()
        compose.onNodeWithText("取消").performClick()
        assertEquals(20000125, app.draft.profile.mainChar)
    }
}
