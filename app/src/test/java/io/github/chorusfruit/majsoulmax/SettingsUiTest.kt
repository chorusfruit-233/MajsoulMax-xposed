package io.github.chorusfruit.majsoulmax

import androidx.compose.ui.semantics.SemanticsProperties
import androidx.compose.ui.test.SemanticsMatcher
import androidx.compose.ui.test.assertCountEquals
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.isToggleable
import androidx.compose.ui.test.isSelectable
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import java.util.concurrent.TimeUnit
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

    private fun ready(): MaxApp {
        val app = compose.activity.application as MaxApp
        compose.waitUntil(15000) {
            shadowOf(Looper.getMainLooper()).idle()
            app.snapshot != null
        }
        return app
    }

    private fun assertNoResourceNumbers() {
        compose.onAllNodes(SemanticsMatcher("raw resource input or ID") { node ->
            node.config.getOrElse(SemanticsProperties.Text) { emptyList() }.any {
                "编号" in it.text || Regex("[0-9]{6,}").containsMatchIn(it.text)
            }
        }, useUnmergedTree = true).assertCountEquals(0)
    }

    @Test fun editWithoutFrameworkAndSaveLocally() {
        val app = ready()
        compose.onNodeWithText("等待框架连接").assertIsDisplayed()
        compose.onNodeWithText("装扮").performClick()
        compose.onNodeWithText("主角色").performClick()
        assertNoResourceNumbers()
        compose.onNodeWithText("搜索角色或皮肤").performTextInput("诗")
        compose.onNodeWithText("诗乃").performClick()
        compose.onNodeWithText("当前皮肤").performClick()
        compose.onNodeWithText("海滩派对").assertDoesNotExist()
        compose.onNodeWithText("搜索名称").performTextInput("绀碧")
        compose.onNodeWithText("绀碧之界").performClick()
        compose.runOnIdle {
            assertEquals(20000125, app.draft.profile.mainChar)
            assertEquals(40012503, app.draft.profile.skin(20000125))
        }
        compose.onNodeWithText("绀碧之界").assertIsDisplayed()
        assertNoResourceNumbers()
        shadowOf(Looper.getMainLooper()).idleFor(350, TimeUnit.MILLISECONDS)
        compose.waitUntil(15000) {
            shadowOf(Looper.getMainLooper()).idle()
            app.snapshot?.config?.profile?.skin(20000125) == 40012503 || app.saveFailed
        }
        compose.onNodeWithText("已存本机 · 待同步").assertIsDisplayed()
        assertEquals(app.message, 20000125, app.snapshot?.config?.profile?.mainChar)
        assertFalse(app.framework.synced)
        val stored = app.getSharedPreferences(PREFERENCES, 0).getString(SNAPSHOT, null)
        val restored = json.decodeFromString<Snapshot>(checkNotNull(stored)).config.profile
        assertEquals(20000125, restored.mainChar)
        assertEquals(40012503, restored.skin(restored.mainChar))
        compose.onNodeWithText("牌局").performClick()
        compose.onNodeWithText("消息类型").performScrollTo().assertIsDisplayed().performClick()
        compose.onNodeWithText("座位顺序与规则").performScrollTo().assertIsDisplayed()
        compose.onNodeWithText("设置").performClick()
        compose.onNodeWithText("恢复内置配置").performScrollTo().assertIsDisplayed().performClick()
        compose.onNodeWithText("取消").performClick()
        assertEquals(20000125, app.draft.profile.mainChar)
    }

    @Test fun quickEditsFlushLatestAndKeepRememberedChoicesUntilReapplied() {
        val app = ready()
        val original = checkNotNull(app.snapshot)
        val changed = original.config.copy(settings = original.config.settings.copy(panelSwitch = true))
        compose.runOnIdle {
            app.edit(changed)
            app.edit(original.config)
            app.edit(changed)
            app.flush()
        }
        compose.waitUntil(15000) {
            shadowOf(Looper.getMainLooper()).idle()
            app.snapshot?.config == changed
        }
        assertEquals(original.revision, app.snapshot!!.revision)
        compose.runOnIdle { app.save() }
        compose.waitUntil(15000) {
            shadowOf(Looper.getMainLooper()).idle()
            app.snapshot!!.revision != original.revision
        }
        assertEquals(changed, app.snapshot!!.config)
    }

    @Test fun invalidEditsAndUnconfirmedImportsDoNotReplaceSavedConfig() {
        val app = ready()
        val original = checkNotNull(app.snapshot)
        val imported = original.config.copy(profile = original.config.profile.copy(nickname = "测试"))
        compose.runOnIdle {
            app.edit(imported.copy(settings = imported.settings.copy(apiUrl = "http://")))
            app.flush()
            assertTrue(app.saveFailed)
            assertEquals(original, app.snapshot)
            app.edit(imported, imported = true)
            app.flush()
        }
        shadowOf(Looper.getMainLooper()).idleFor(500, TimeUnit.MILLISECONDS)
        assertEquals(original, app.snapshot)
        compose.onNodeWithText("确认导入").assertIsDisplayed()
        compose.runOnIdle { compose.activity.onBackPressedDispatcher.onBackPressed() }
        compose.onNodeWithText("还有未保存的更改").assertIsDisplayed()
        compose.onNodeWithText("继续编辑").performClick()
        compose.onNodeWithText("确认导入").performClick()
        compose.waitUntil(15000) {
            shadowOf(Looper.getMainLooper()).idle()
            app.snapshot?.config == imported && !app.reviewingImport
        }
        assertNotEquals(original.revision, app.snapshot!!.revision)
    }

    @Test fun namesFollowRoleChangesAndMultiSelections() {
        val app = ready()
        compose.onNodeWithText("装扮").performClick()
        compose.onNodeWithText("主角色").performClick()
        compose.onNodeWithText("搜索角色或皮肤").performTextInput("ichihime")
        compose.onNodeWithText("一姬").performClick()
        compose.onNodeWithText("当前皮肤").performClick()
        compose.onNodeWithText("搜索名称").performTextInput("一姬 海滩")
        compose.onNodeWithText("海滩派对").performClick()
        compose.onNodeWithText("加入当前角色与皮肤").performScrollTo().performClick()
        compose.runOnIdle { assertEquals(listOf(listOf(200001, 400103)), app.draft.profile.randomCharPool) }
        compose.onNodeWithText("主角色").performScrollTo().performClick()
        compose.onNodeWithText("搜索角色或皮肤").performTextInput("美树")
        compose.onNodeWithText("二阶堂美树").performClick()
        compose.onNodeWithText("初始装扮").assertIsDisplayed()
        compose.onNodeWithText("海滩派对").performScrollTo().assertIsDisplayed()
        compose.onNodeWithText("星标角色").performScrollTo().performClick()
        compose.onNodeWithText("搜索名称").performTextInput("一姬")
        compose.onNode(hasText("一姬") and isToggleable()).performClick()
        compose.onNodeWithText("确定").performClick()
        compose.runOnIdle { assertEquals(listOf(200001), app.draft.profile.starCharacter) }
        compose.onNodeWithText("隐藏角色").performScrollTo().performClick()
        compose.onNodeWithText("搜索名称").performTextInput("诗乃")
        compose.onNode(hasText("诗乃") and isToggleable()).performClick()
        compose.onNodeWithText("取消").performClick()
        compose.runOnIdle { assertTrue(app.draft.profile.hiddenCharacters.isEmpty()) }
        assertNoResourceNumbers()
    }

    @Config(sdk = [35], qualifiers = "w390dp-h840dp-xhdpi")
    @Test fun skinSearchCanAlsoChangeTheCharacter() {
        val app = ready()
        compose.onNodeWithText("装扮").performClick()
        compose.onNodeWithText("主角色").performClick()
        compose.onNodeWithText("搜索角色或皮肤").performTextInput("海滩派对")
        compose.onNodeWithText("一姬 · 海滩派对").performClick()
        compose.runOnIdle {
            assertEquals(200001, app.draft.profile.mainChar)
            assertEquals(400103, app.draft.profile.skin(200001))
        }
        compose.onNodeWithText("一姬").assertIsDisplayed()
        compose.onNodeWithText("海滩派对").assertIsDisplayed()
        assertNoResourceNumbers()
    }

    @Test fun chooseDecorationsByCategoryAndName() {
        val app = ready()
        compose.onNodeWithText("装扮").performClick()
        compose.onNodeWithText("称号").performScrollTo().performClick()
        compose.onNodeWithText("搜索名称").performTextInput("原初")
        compose.onNodeWithText("原初之火").performClick()
        compose.onNodeWithText("加载背景").performScrollTo().performClick()
        compose.onNodeWithText("搜索名称").performTextInput("圣诞惊喜")
        compose.onAllNodesWithText("圣诞惊喜-2022").assertCountEquals(1)
        compose.onNodeWithText("圣诞惊喜-2022").performClick()
        compose.onNodeWithText("确定").performClick()
        compose.onNodeWithText("本地标识").performScrollTo().performClick()
        compose.onNodeWithText("主播").performClick()
        compose.onNodeWithText("立直棒").performScrollTo().assertIsDisplayed()
        compose.onNodeWithText("第二套").assertIsDisplayed().performClick()
        compose.runOnIdle { assertEquals(1, app.draft.profile.presetIndex) }
        compose.onNodeWithText("添加装扮").performScrollTo().performClick()
        compose.onNodeWithText("搜索名称").performTextInput("头像")
        compose.onNode(hasText("头像框") and isSelectable()).assertIsDisplayed().performClick()
        compose.onNodeWithText("选择装扮类别").assertDoesNotExist()
        compose.onNodeWithText("头像框").performScrollTo().performClick()
        compose.onNodeWithText("咸鱼立直棒").assertDoesNotExist()
        compose.onNodeWithText("搜索名称").performTextInput("豆芽")
        compose.onNodeWithText("头像框-豆芽").performClick()
        compose.runOnIdle {
            val p = app.draft.profile
            assertEquals(600002, p.title)
            assertEquals(listOf(221201), p.loadingBg)
            assertEquals(1, p.verified)
            assertEquals(listOf(Slot(5, 305500)), p.viewsPresets[1])
        }
        assertNoResourceNumbers()
    }
}
