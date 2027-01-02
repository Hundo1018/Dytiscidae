# OBSERVE3 結果：看著模擬來演化。記錄是忠實的，各個物理量的變化排得出順序，但照估計的方向走，在已經好的設計上沒有用：不採用

> **2026-12-26 補註**：這份結果裡凡是出自搜尋存檔的數字（升力、每瓦升力、拉力、游速、總分、排名、誰是各起點最好的一台），都是起步幾拍的讀數，不是穩定值；清單與修正見 `docs/AUDIT_READINGS_2612.md`。


2026-12-23。判準見 `PREREG_OBSERVE3.md`（先於任何結果提交，1a7e97f），門檻一個都沒有改。
程式：`observe3.py`（記錄器 `Watch`、三種估計、候選開洞、各項試驗）與 `evolve3.Normal.draw(way=…)`（帶方向的抽樣，預設關閉）。

- 處理器的部分：雲端容器 2 核心，12 格，三個起點（天蛾、海雀、蝙蝠），`results/observe3/try_*_12.json`、`open_hawkmoth_12.json`、`made_8seeds.json`。免費。
- GPU 的部分：Modal RTX PRO 6000，48 格，存檔裡八個起點各自最好的一台（天蛾、海雀、蝙蝠、蝴蝶、蜻蜓、DelFly、龍蝨、魟魚），
  每台 8 個隨機方向加三種估計各一個方向，步長都是 3 個基因組單位，`out/observe3/pilot48.json`。255 秒。
- 圖：`results/模擬記錄裡看得到什麼.png`（海雀 #325，32 格，處理器）。

「格」是一個翼長分成幾格。`w3` 是三個固定狀態分數（升力÷體重、每瓦升力、水中拉力÷體重）各過計分曲線後的幾何平均。

## 做了什麼

一次模擬裡，翼面上每個標記點、每個時刻的受力與做功本來就算出來了。`Watch` 把它依一拍的 24 個相位記下來。
然後問：基因組的每個數字改一點，分數會變多少？不重跑流場，只把改了之後的動作與外形（沒有流體時跑 2.5 拍得到）代回記錄，用三種假設估：
A 流速不變、B 受力不變、C 每個點自己的係數不變（主要）。估出來的方向拿去引導抽樣；另外從記錄找「拿掉哪一塊材料最有利」。

## 結果

| 判準 | 條件 | 量到 | 門檻 | 結果 |
|---|---|---|---|---|
| 1 記錄對求解器自己的總和 | 12 格，三個起點，衝量（空氣／水） | 天蛾 0.78%／2.24%、海雀 4.36%／0.39%、蝙蝠 0.72%／0.29% | ≤ 3% | 六個裡五個過；海雀空氣不過 |
| | 同上，交給流體的功率 | 最大 0.98% | ≤ 5% | 過 |
| | 有記錄對沒有記錄，三個分數 | 完全相同（差 0） | < 1e-9 | 過 |
| 1 同上，48 格八台（GPU） | 衝量、功率、有無記錄 | 衝量最大 2.13%（龍蝨，水）、功率最大 1.99%（天蛾，水）；差 0 | 同上 | 過 |
| 2 估計有沒有用，12 格三個起點 | C：估計的梯度對實算梯度的餘弦；照估計走的一步對 8 個隨機步 | 餘弦 −0.67、+0.58、+0.50，中位數 +0.50；勝 16／24（0.67）：天蛾 0／8、海雀 8／8、蝙蝠 8／8 | 餘弦 > 0.3 且勝率 ≥ 0.7 才採用 | 介於中間：不採用 |
| | A、B（並列） | A 餘弦 +0.57、+0.61、+0.53；B −0.65、+0.56、+0.51（它們自己的一步在 12 格沒有跑） | — | A 是事後發現，要在 GPU 上再過一次 |
| 2 同上，48 格八台最好的設計（GPU） | C | 餘弦 −0.50、+0.58、−0.22、−0.72、−0.79、−0.95、+0.21、+0.16，中位數 −0.36；勝 27／64（0.42） | 餘弦 < 0.1 是沒有用 | **沒有用** |
| | A、B | A：中位數 −0.44，勝 15／64；B：−0.78，勝 12／64 | | A 的線索沒有成立 |
| 3 假地形上的用法 | 方向與真梯度的餘弦 0.5，8 個種子 | 7 個的最高分較高 | ≥ 6 個 | 過 |
| | 餘弦 0（方向是亂的） | 最高分中位數 0.582 對 0.588（0.99 倍） | ≥ 0.97 倍 | 過 |
| 4 開洞候選，人造的記錄 | 一塊區域受力方向相反且耗功 | 第一個候選落在那一塊裡 | 落在裡面 | 過 |
| 4 流場裡（只記錄），天蛾 12 格 | 拿掉估計最該拿的一塊，對拿掉同面積的別處 | `w3`：原來 0.637；估計選的 0.478；別處 0.600、0.617（第三處沒有開成） | 無 | 估計選的那塊最差（估計說會 +0.25%） |

## 怎麼讀

- **記錄本身可用。** 48 格時，每個標記點、每個相位的力與功率加起來，和求解器自己累加的差 2.2% 以內，而且開不開記錄結果完全相同。
  12 格時海雀在空氣裡差 4.4%，是格子太粗。圖裡的例子（海雀 #325，32 格）：計分方向的力有 42% 來自翼展外側三分之一（那裡只佔面積 17%），
  空氣與水都是；交給流體的功率裡，力方向相反時付出的佔 2.1%（空氣）與 4.0%（水），集中在後緣近翼尖的一小段。
- **各個物理量分開看，估計排得出順序。** 48 格八台、每台 9 個步（8 個隨機加估計自己的一個），C 的估計值對實算值的等級相關（八台的中位數）：
  升力 +0.88、空中功率 +0.78、水中拉力 +0.88；正負號一致 56／72、55／72、57／72。
- **合成分數的方向估不準。** 這八台已經在計分曲線變平的地方：隨機走 3 個單位多半掉 1–5%，照估計的方向走掉得更多
  （`w3` 的對數變化：−0.05、+0.05、−0.01、−0.36、−0.15、−1.28、+0.02、+0.03；估計說會 +0.07 到 +0.28）。
- 12 格的弱起點上（海雀 `w3` 0.18、蝙蝠 0.13）同一個做法一步漲很多（對數 +0.64、+1.28，各勝過 8 個隨機步），已經好的天蛾起點（0.64）則 0／8。
  兩組試驗的格子、設計、好壞都不同，不能直接比。它指向兩個可能：離最好還遠時有用、靠近時沒用；或步長 3 太大。兩個都還沒有驗證。
- 開洞：唯一一次流場裡的對照，估計選的位置比隨機位置差。12 格時那個洞的半徑只有 0.36 格，這個試驗本身的解析度不夠，不能當結論。

## 結論

照事先寫的判準：**不採用**。`evolve3.Normal.draw(way=…)` 留在程式裡、預設關閉（不給方向時，抽出來的和原來完全相同，有測試）。
記錄器可以留著當診斷：它不改變結果；48 格時一台帶記錄的計算（空氣與水各一次）在 GPU 上是 2–4 秒，不帶記錄的沒有另外計時。

## 如果要往下做（要花 GPU，這次沒有做）

1. 48 格、不是最好的設計（存檔中段或隨機設計）重做判準 2，步長 0.5、1、3 各一次：分清楚是「靠近最好時沒用」還是「步長太大」。
   照這次的速度每台約 30 秒，16 台三種步長約 0.5 美元（估計只要算一次，試驗步多兩倍）。
2. 不合成分數：三個量各自的估計當成多目標的方向（各自的排序是估得出來的）。
3. 開洞與補材料的判斷在 48 格以上重做，洞至少 3 格寬；現在沒有證據說它有用。

## 途中改了什麼、出了什麼錯

- 第一次在 GPU 上跑，第一台就停：記錄器要讀後端的 `over`（解算器的一個常數），處理器的後端有，GPU 的沒有。花掉約 4 秒 GPU。
  已補上（`flow3_cuda.py`），並加一項靜態檢查（`tests/test_observe3.py`：各支程式向後端要的東西，兩種後端都要有）與一個變異（被抓到）。
  原因是這支程式只在處理器上跑過，而我在付錢之前沒有先做這個比對。重跑前另在處理器上把先導整條路徑跑了一台（12 格，469 秒）。
- 12 格的三個試驗是在剛度上限修正之前的薄片上跑的（修正後 12 格的薄片不同，見 `RESULT_EVOLVE3.md`「第二個錯」）；48 格的先導用定案後的程式。
  方法的問題不受影響，但那三個檔案用現在的程式不會重現到同樣的數字。
- 寫這支程式的子代理在回報前隨工作階段中斷；它的測試（`observe3 checks passed`）與八個變異（8／8）由主線重跑，結果由主線讀檔案寫成。

## 花費

GPU 先導 255 秒約 0.25 美元，加 8 個處理器核心約 0.03 美元；失敗的那次約 4 秒。處理器的部分免費。

## 2026-12-27 補：外形往外、往內，照記錄挑的對隨機的（處理器，12 格，免費）

使用者 18:34：拓樸演化是「根據訓練過程決定是否增減自己的形狀（不限形狀）」。第二輪搜尋裡的開孔與切口是三分之一的設計隨機加的（`evolve3.OPENED`），不看模擬；
這份結果當初判「不採用」之後，照記錄增減材料這條路就關著，而且外形的移動（`edges`）從來沒有在流場裡試過，只試過一次開孔（12 格，洞比一格小）。
當時的讀數又是起步幾拍的。所以重做，這次試外形：

`observe3.py edge NAME OUT.json cells=12 picked=4`（`try_edges`）：起點帶記錄跑一次，`take_away` 說每個點的材料值多少，`edges` 挑出四個外形的移動；
另外四個移動的位置與方向用抽的；九台一起在流場裡跑（空中、水中固定），讀三個固定讀數合起來的分數。結果在 `results/observe3_edges/`。

| 對照 | 起點 | 照記錄挑的（分數對數的變化，平均；變好的個數） | 抽的 |
|---|---|---|---|
| 位置與增減都用抽的 | 海雀、蝙蝠、天蛾 | +0.050；12 個裡 12 個 | −0.092；12 個裡 1 個 |
| 抽的也只補材料（`alike=1`） | 同上 | +0.054；12 個裡 11 個 | +0.021；12 個裡 10 個 |

- 挑的十二個全是「補材料」（海雀補在翼尖後緣、蝙蝠補在前緣、天蛾補在翼尖）；第一組抽的多半是「削材料」。所以第一列說的是：**該補還是該削，記錄判斷得出來。**
- 第二列比的是位置：海雀 +0.077 對 +0.012，蝙蝠 +0.060 對 +0.030，天蛾 +0.024 對 +0.021。有差，但證據弱：12 格時看得見的移動位置很少，
  抽的有五個剛好抽到和挑的同一個；同一台設計在兩次試驗裡的分數自己就差 0.3 %（同一批裡別台的盒子不同）。
- 記錄這次沒有建議任何一個「削」，所以「把沒用的材料拿掉」還沒有驗到；只有三個固定讀數，沒有游泳、沒有放開飛；只有起點，沒有演化過的設計；只有 12 格。

## 2026-12-27 晚：一步一步照記錄增減，每一步由流場決定收不收（處理器，12 格，免費）

使用者 19:28：不需要伴隨法，啟發式做法只要夠高效實用。`observe3.py climb NAME OUT.json`（`climb`）：設計帶記錄跑一次，記錄提出 3 個外形移動和 1 個開孔；
和現在的設計放在同一批進流場；最好的一個如果讀數比現在的高就取代它，否則不動；步長失敗減半、成功加半。對照（`by=lot`）：同樣的流程，移動用抽的。
每條 6 輪、30 台次（含帶記錄的那一次）。讀的是三個固定讀數合起來的分數。結果在 `results/climb12/`。

| 起點 | 做法 | 分數 | 6 輪裡收了幾步 | 提出的移動裡比現狀好的 |
|---|---|---|---|---|
| 蝙蝠 | 照記錄 | 0.320 → 0.446（+39 %） | 6 | 18 個裡 16 個 |
| 蝙蝠 | 抽的 | 0.321 → 0.402（+25 %） | 3 | 24 個裡 5 個 |
| 海雀 | 照記錄 | 0.256 → 0.278（+8.5 %） | 1 | 18 個裡 3 個 |
| 海雀 | 抽的 | 0.256 → 0.301（+18 %） | 2 | 24 個裡 4 個 |

- 蝙蝠：照記錄的每一輪都有收，升力／重量 0.78 → 1.12。
- 海雀：照記錄的第一步有收，之後五輪提的是同樣三個「再補」，流場每次都說變差；抽的反而走得遠。記錄的估計是線性外推，過了頭它自己看不出來。
  已改：同一個移動被流場否決兩次（第二次是一半長）之後，在設計改變之前不再提（`shut`）。改了之後還沒有重跑。
- 記錄從頭到尾沒有提出任何「削」或開孔被收。
- 只有兩個起點、12 格、三個固定讀數；同一台設計在不同批裡的分數差到 0.8 %（蝙蝠 0.3444 對 0.3416）。

## 2026-12-27, late: a record read eight ways, a shape of its own field, and the flow as judge on all eleven starts

The user (2026-12-27): a shape is to be added to and taken from place by place by what the fluid shows (speed, pressure, vorticity,
friction, what is unsteady, the force over the beat), no adjoint, a heuristic that is practical; and it is not to be bound to a form.

What was built (commit 157fd6f; `observe3.py`: `Watch`, `signs`, `reshape`, `fitted`, `grow`; `genome3.py`: ``free``):

- The record of a watched run tells the pressure's part of every marker's push from the friction's, keeps push and fluid velocity beat by
  beat, and looks at the fluid itself once a phase of the last beat: its velocity at every marker, also where the sheet has no material,
  and its vorticity two cells off the sheet on either side.  The velocity read off the grid is within 9 to 11 % (rms) of the one worked out
  from the markers' push, correlation 0.98 (hawkmoth start, 12 cells, half a beat).  Friction is 0.02 % of the power handed to the fluid there.
- `signs` reads a record eight ways; each says for every place what taking material or adding it is worth.
- A design carries a field of its own for each sheet, added to the sheet's distance to its outline, so any place of the patch can have
  material or none.  `reshape` switches the places where a reading is highest, so much of the material as is asked: the way of BESO
  (Huang and Xie 2010), with what the fluid shows in the place of the structural sensitivity number.
- `grow`: the readings and the lot propose, every change goes through the flow beside the design, the best is kept only if it reads
  better, and a round's places are dealt by Thompson sampling on what has read better so far.

The rehearsal: all eleven starts, 12 cells, the search's own beats, 3 rounds of 4 changes, `results/grow12` (176 runs, tree clean at 157fd6f).
Numbers are what the three held numbers count together (`numbers`), each change against the design in the same batch.

| way | tried | read better | material changed (median) | shown to the fluid (median) | change of the reading: median (quartiles) |
|---|---|---|---|---|---|
| taking, by a reading | 77 | 3 | | | |
| taking, by lot | 19 | 0 | | | |
| taking, all | 96 | 3 | 4.0 % | 0.72 of before | -38.5 % (-65.7 to -17.4) |
| adding, by a reading | 35 | 25 | | | |
| adding, by lot | 1 | 0 | | | |
| adding, all | 36 | 25 | 5.0 % | 1.08 of before | +3.9 % (-1.1 to +11.0) |

By source, read better of tried: load more 11/12, curl more 6/8, phase more 3/3, shear more 2/3, through more 1/2, pressure more 1/3,
whole more 1/4; pressure less 1/6, phase less 1/15, shear less 1/22, load less 0/9, whole less 0/8, unsteady less 0/17; lot less 0/19, lot more 0/1.
By start, first to last: bat 0.320 to 0.397, jellyfish 0.120 to 0.165, manta 0.168 to 0.203, hawkmoth 0.542 to 0.562, butterfly 0.342
to 0.355, delfly 0.017 to 0.089, beetle 0.004 to 0.009, rotor 0.027 to 0.028; alcid 0.256, dragonfly 0.252 and flyingfish 0.000 kept nothing.
Adding among the changes tried, start by start in the order they were run: 1/12, 6/12, 7/12, 2/12, 8/12, 0/12 and 1/12, 5/12, 6/12, 0/12, 0/12
(a start with none could show no addition at this grid).

What this does and does not say:

1. The procedure runs on every start, and the places move to what reads better without a share set by hand.
2. Taking material cannot be judged at 12 cells.  The solver hides the last cells before every edge and opening (`machine3.drawn_in`), so a
   pick of 4 % of the material showed the fluid 28 % less.  Two of the three that read better are on starts that read next to nothing
   (beetle 0.004, rotor 0.027).  It needs 48 cells, where that band is a quarter as wide against the wing.
3. Adding reads better 25 times of 36, but there is no control: the lot got one place.  On 2026-12-27 (above) additions by lot gained in
   10 of 12 too.  Most starts lift less than their weight at 12 cells, and more wing reads better wherever it is put; the numbers and
   the size of the machine can already do that.
4. Growth ends at the patch's rim (`design3._skin`: 5 % beyond the start's wing), so additions are slivers along the outline.
5. Only the three held numbers decide; nothing of a machine let go.  Not in the search yet (`evolve3`).

The picture: `python experiments/field/draw_grown.py OUT.png results/grow12/a results/grow12/b`.

## 2026-12-28: room round every start's patch, so that a shape can grow past it

Point 4 of the section above: growth ended at the rim of the start's patch.  What was built (`design3.widen`, `design3.room`, `Skin.part`,
`genome3.on_grid`, `observe3.reshape`):

- The reference grid goes on past the start's own patch (u, v in 0 .. 1 as before): half its length past the tip, half its width past each long
  edge, nothing past the root.  It was 81 x 65 places and is 121 x 129, the old ones among them.  Both halves are typed.
- Closed to growth: what lies past the root, in the body, or nearer to the material of another sheet or of an image than to the sheet's own.
  Open room, in areas of the start's wing: 1.3 (jellyfish, the dragonfly's hind wing) to 2.1, and 4.7 for the flying fish's tail.
- The solver is given the start's patch, and of the room only so much as has material in it, with more points and not the same ones further
  apart, as long as the 255 points a sheet may have allow it.
- The genome's numbers stay about the start's own patch and end at its rim; only ``free`` reaches past it.
- A wing that grows past its tip gets as much longer a beat in the solver's steps as it reaches further, so its tip goes no faster through the cells.
- `reshape` no longer picks places that would hang on nothing (`trim` took them away again unseen).

**The starts are what they were.**  121 designs (the eleven starts at 12, 24 and 48 cells; 88 random rows of numbers, half of them with a random
old field up to the rim) built by the code of fb11b08 and by this: what the solver gets is the same to the last bit; the weight of 4 differs in
the last place (3e-16).  The eleven shapes `grow` kept on 2026-12-27 (`results/grow12`), at 12 and 48 cells: the same to the last bit.  In the flow (12 cells, `observe`), before and after, lift over weight, lift a watt, pull over weight:

| start | before and after (the same to the last bit) | s before (processor) | s after (processor) |
|---|---|---|---|
| jellyfish | 1.1077 / 0.00092 / 1.8725 | 78 (46) | 67 (44) |
| alcid | 1.0135 / 0.02326 / 0.9560 | 81 (43) | 60 (42) |
| hawkmoth | 1.9019 / 0.06743 / 1.8658 | 159 (72) | 88 (69) |
| dragonfly | 1.7098 / 0.00683 / 1.4278 | 124 (67) | 107 (66) |
| butterfly | 1.2259 / 0.01903 / 2.3242 | 139 (89) | 131 (87) |
| delfly | 0.5084 / 0.00139 / 0.3579 | 30 (27) | 40 (27) |
| bat | 0.7828 / 0.04248 / 2.3360 | 94 (62) | 94 (62) |
| beetle | 0.9470 / 0.00795 / 0.0485 | 116 (77) | 116 (76) |
| flyingfish | 1.2202 / 0.02060 / 0.0000 | 65 (43) | 65 (43) |
| manta | 0.8535 / 0.01015 / 0.9225 | 57 (38) | 55 (38) |
| rotor | 0.2279 / 0.00230 / 2.5502 | 75 (50) | 76 (49) |

**Why the solver is not given the whole grid.**  At 48 cells that is 25 x 10 points and 2 to 3.4 times the markers, with the points across up to 11.8
cells apart where 3.8 is the most now (manta).  At 12 cells the hawkmoth start took 87 s of the processor for 69 and read 1.7946 / 0.05157 / 1.6162 for
1.9019 / 0.06743 / 1.8658: 6, 24 and 13 % off for the same wing.

**Growth past the rim** (`reshape`, 8 changes of 6 %, places chosen by hand and not by a reading; 12 cells; each beside its start in one batch):

| start, where | wing area | of it past the old rim | shown to the fluid | lift/weight, lift a watt, pull/weight | together |
|---|---|---|---|---|---|
| hawkmoth, the tip | x 1.59 | 0.29 | x 1.25 | 1.908, 0.0681, 1.864 to 1.704, 0.0275, 2.345 | 0.542 to 0.417 |
| delfly, the trailing edge | x 1.59 | 0.33 | x 1.85 | 0.508, 0.0014, 0.358 to 1.023, 0.0013, 0.778 | 0.017 to 0.085 |
| jellyfish, out and to one side | x 1.60 | 0.33 | x 1.64 | 1.155, 0.0010, 1.872 to 3.454, 0.0016, 3.045 | 0.124 to 0.173 |

All three can be built at 12 and at 48 cells.  That it can grow is shown, not that it should.

**At 12 cells a change that crosses the rim is not read fairly.**  The solver takes the sides of what it is given for edges and hides the last 1.3 cells
before them (`machine3.drawn_in`); on so coarse a grid the start's patch ends within that of its wing.  With one empty row and one empty column
a side more, and no material added, the starts show the fluid: hawkmoth +13 %, beetle +12 %, rotor +12 %, flyingfish +4 %, dragonfly -14 %, the
other six 1 % or less.  In the flow the hawkmoth then reads 2.0440 / 0.06774 / 1.9427 (lift +7.5 %), the bat 0.7799 / 0.04134 / 2.3121 (within 2.7 %).
At 24 and 48 cells the same step shows within 0.7 %.  So changes past the rim are to be judged at 24 cells or more.

**What the main line ran again before taking this in** (2026-12-28; the section above is the report of a subagent):

- What the solver is given, built by fb11b08 and by this, for 7 starts (hawkmoth, alcid, manta, jellyfish, flyingfish, delfly, rotor) x 3 rows of
  numbers (the start, and two drawn at 0.7 and 1.5 standard deviations) x air and water x 12 and 48 cells: 84 builds, 1,728 arrays, none differs.
- `tests/test_observe3.py`, `test_evolve3.py`, `test_attitude3.py`, `test_flow3.py`, `test_turn3.py`, the cheap suites and the constants check: green.
- The nine mutations proposed, each once: caught, eight by the check that names the fault and one (`design3-the-solver-is-given-the-whole-room-round-a-patch`)
  by a crash in the build.  Two older mutations whose target lines this change had moved were given their new lines and run again: caught.
- Not run again here: the eleven flow runs of the table (before = after) and the three grown machines.  `grow` with its own readings has not been
  run with the room open, on any grid; nothing here was on a card.

## 2026-12-28, later: what grew past the rim was a strip, and why

The first run of `grow` with the room open (hawkmoth and delfly, 12 cells, 4 rounds of 6; `results/grow12_room`, not in the repository) ran through:
hawkmoth 0.542 to 0.560 with two changes kept of 24 tried (both adding; none of the 12 that took material read better), delfly 0.017 to 0.048 with two kept.
Of the hawkmoth's field, 5,373 of 5,584 changed places lie in the room past the old rim. The picture showed the fault: what was added stood
straight out from the rim as strips one marker wide and a marker and a half long.

Why: `lay` carried what the outermost marker reads on unchanged into the room, so every place straight out from the best marker at the rim was as good
as that marker, and `reshape` took them in a row. Mended: past the outermost marker's own strip a reading falls off with the way (`FADES`, to 1/e in
one marker), as in BESO a place with no material has only what the smoothing brings it from material beside it. With one marker at the rim
reading three times the others, what is added behind it now lies 3.2 markers along the rim and 1.2 out. One mutation, caught.

None of this says which shapes are better: 12 cells does not read a change across the rim fairly (above), and the two numbers per start are one seed.

The same run again with the fading (74bffd2; hawkmoth and delfly, 12 cells, 3 rounds of 6, seed 0; `results/grow12_room2`): hawkmoth 0.542 to 0.568, delfly
0.017 to 0.068, each with two rounds of three keeping a change. Adding read better 8 of 18 by a reading (pressure 5 of 6) and 1 of 3 by lot; taking
0 of 12 and 0 of 3. In the picture what is added now lies along the rim in bands a marker or two deep, no longer in strips straight out; it is
still as blocky as the markers of this grid are, and the hawkmoth's band along its leading edge joins the old wing only in places. Two starts, one
seed, a grid that does not read a change across the rim fairly: a check that the path runs and of what the shapes look like, not a result.

## A change is taken only beyond what its beats scatter (2026-12-28, evening)

**What was wrong.** A round of the shape step put up to six changes to the flow and took the one that read highest if it read higher than the
design itself (`kept = got[best] > got[0]`). A reading at 48 cells scatters from beat to beat by about 2 % (`RESULT_WHOLE3.md`, last section). If
six changes change nothing and all seven readings scatter alike, the design itself is the highest of seven one time in seven: a change is taken
six rounds in seven. At noon 27 of 30 rounds took one (`RESULT_CHECK48.md`, T). The gains of the 27 taken, from the stored rounds: under 1 %
five, 1 to 3 % eight, 3 to 5 % one, over 5 % thirteen. About half of what was taken was of the size of the reading's own scatter; the gains
reported for delfly (+1 %), butterfly (+3 %), hawkmoth and dragonfly (+4 %) are not established. The large ones (beetle, flyingfish, alcid,
manta, jellyfish) are far outside it. The pairs of a reading's place against one by lot are within a round and are not touched by this.

**What exists for it.** Many changes against one control, each compared with it: Dunnett's test (in `scipy.stats`) for equal scatter, or a
t-test for each with the chance divided by their number (Bonferroni). The runs here do not scatter alike (a clapping start's beats scatter three
times an alcid's), so each change is held against the base by Welch's t, and the round's changes share the chance. Noisy search has other
answers (reading everything again, racing, ranking by a lower bound); reading again costs a run each, and a run already has ten beats in it.

**The rule** (`observe3.gain`, `growing(sure=SURE)`). For the base and for each change, every settled beat of the air run gives what lift over
weight and lift a watt add to the three numbers' product, every settled beat of the held run what pull over weight adds. The gain is the
difference of the means; its standard error comes from the scatter of the four runs' beats; the chance of so large a gain from nothing is
Welch's, one-sided. A change may be taken if it reads better as before and that chance times the number of changes in the round is under
`SURE` = 0.05 (typed: the usual one in twenty). A run that had not settled, or was not read beat by beat, tells nothing and is not taken.
The beats of every design of a round are now kept with the round (`beats`); at noon they were not, which is why the 27 cannot be judged again
one by one.

**What the rule does, on made-up beats** (`observe3.py rates`, 2,000 rounds each; a base and six changes, one of which lifts and pulls so much
more; beats scatter by the quartiles of the 36 stored series; `results/round0/rates.json`):

| beats scatter | nothing | +1 % | +2 % | +3 % | +5 % | +10 % |
|---|---|---|---|---|---|---|
| 1.6 % | 3.1 % | 27 % | 86 % | 99.7 % | 100 % | 100 % |
| 2.1 % | 3.9 % | 17 % | 60 % | 94 % | 100 % | 100 % |
| 4.1 % | 3.2 % | 6 % | 15 % | 32 % | 82 % | 100 % |

A change that does nothing is taken in 3 to 4 rounds of a hundred, where it was 86. A gain of 3 % is found in 94 of a hundred where beats scatter
2 %; of 1 % seldom. Small gains are given up: that is the price, and it is the side the user asked to err on.

**In the search.** A trial's five numbers were already read a standard error low (`worth3.five`). Each row now also has the top of its band
(`worth_high`, `worth3.high`: the same readings a standard error high), and what the search reports as found is the group that the best's own
scatter does not tell from it (`evolve3.leading`), not its first. Which design stands in a cell is still decided by the worths as read: both
are lower bounds already, and asking for more would shut out a gain that comes in steps each smaller than the scatter.

**Checks.** `tests/test_observe3.py`: a 15 % gain at 2 % scatter is sure (chance 3e-16) and the same design again is not; of 300 made-up rounds
of six changes that change nothing the rule takes one in 10, reading better alone in 252; inside `growing` a change that reads better but is not
sure is not taken, 0.03 is not enough for one of three, and a design whose beats cannot tell is not taken. `tests/test_evolve3.py`: the band and
the leading group. Five mutations, each run once and caught by the check that names it. Not on a card.

## 2026-12-29: what was still owed of "a shape of its own field" is in round 0's own rows

Two things were owed (the plan, item 2): `grow` run with its own readings and the room open, and changes that cross the old rim judged at 24
cells or more.  Round 0 of 2026-12-28 did both at 48 cells on all eleven starts (`results/round0/card/search/shapes.jsonl`, 44 changes of 4 %
of the area, each beside its design in one batch).  Read from what it kept:

| start | what was kept | places changed | of them past the old rim |
|---|---|---|---|
| alcid | less, by the reading of beat-to-beat difference | 1,425 | 0 |
| manta | more, by the flow through the sheet | 7,092 | 6,327 |
| bat | more, by lot | 2,645 | 2,500 |
| hawkmoth | more, by the fluid's turning | 5,871 | 5,574 |

Three of the four changes that were sure beyond their beats' scatter lie almost wholly in the room past the start's patch.  By reading and way,
tried / read better / sure: adding by lot 8 / 6 / 2, by the flow through 4 / 3 / 1, by the turning 3 / 3 / 1, by the whole load 5 / 3 / 0;
taking by the load 4 / 1 / 1, by the beat-to-beat difference 1 / 1 / 1, by lot 3 / 0 / 0, by the whole load 4 / 0 / 0.  One round, so no
reading is shown to beat the lot here (adding by lot was sure twice in eight).

What a shape still cannot do: the number of sheets a start has is fixed (a hole can open in a sheet and a sheet can grow past its rim, but no
new sheet appears and none splits in two for the solver), and a sheet has at most 255 points.

## A removal that reads the same is taken (2026-12-30, the user)

A change that takes material away and reads the same as the design it was made from is taken; one that adds is taken only for a gain, as
before.  "The same" is by the test a gain is held to, turned round: the chance of a reading this low or lower if the change did
nothing, times the changes tried, is not under `SURE` (`grow`'s ``same``).  One that reads better beyond its scatter is still taken
first.  In round 0's stored shape rows (11 rounds, 17 removals and 27 additions tried, 4 changes taken) 3 of the 7 rounds that took
nothing had a removal that reads the same, and would have taken it.

What it does not guard against: each such step may lose up to what the beats scatter, and steps add up.  A start's best is read
once more every round (`evolve3`), which is where a slide would show.
