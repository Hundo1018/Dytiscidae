# 3D 流程裡哪些是憑感覺選的（2026-12-26）

兩個子代理唯讀盤點（程式裡的數字；方法與效率），我對過其中引用的原始碼行。接在 `docs/AUDIT_READINGS_2612.md` 之後。

## 總數

程式裡會影響分數、門檻、排名、物理精度或成本的數字，盤點成 55 組：
**有量測依據 7 組，註明是自己選的 4 組，程式裡找不到理由 39 組，只靠一台或一種格子 4 組，已知不夠 1 組。**（子代理的分組；理由若只寫在別的文件裡會被算成「找不到」。）

## 影響最大的十二項，與該怎麼定

| 項目 | 現在怎麼來的 | 該怎麼定 | 現況 |
|---|---|---|---|
| 總分的陡度 `STEEP`（4、1、1、−1、4） | 一個舉例加一次觀察 | 擾動後看排名穩不穩 | **已量**（下一節） |
| 總分的半值 `HALF`（游速 0.5、每公尺 0.05） | 自己選；註解還把 0.05 J/m 說成「一個體重」，實際是半個 | 同上；註解已更正 | **已量** |
| 讀幾拍 | 人選 | 逐拍讀、到穩定才停（`settle3.told`／`enough`／`beat_by_beat`） | **已接進評分**（`evolve3.SETTLE`：空中與固定至少 10 拍、最多 14；游最多 20）；每拍與每次讀取的力、力矩、功率、速度都存下來（列裡的 `each`、資料夾的 `looks/`）。規則只用編的序列量過誤判率，真實設計的長跑會在下一輪自己的紀錄裡看到 |
| 讀數不重複時 | 只標記、照樣計分 | 不計分 | **已改** |
| 格子 `CELLS=48` | 沒有理由；72 對 96 只比過 5 台，48 對 72 混著別的改動 | 收斂量測：多台、三種格子 | 要 GPU |
| 時間步長 `TIP=0.1` | 沒有理由；16 格每減半力多 8–10 %，48 格沒量 | 同一次收斂量測 | 要 GPU |
| 水中 3 拍／4 拍 | 沒量 | 同一次量測，逐拍存 | 要 GPU |
| 十一個起點的頻率與剛度 | 用起步讀數調的 | 用新讀法重調 | 要 GPU |
| 下水門檻 `HOPE=0.75` 與 1.3 倍 | 沒有理由 | 用存檔回放：被擋掉的設計裡有多少其實會進前段 | 可在處理器上做，還沒做 |
| 出水的力氣上限 `BURST=2` | 自己選（沒選馬達） | 選定馬達規格，或報成曲線不設上限 | 使用者決定 |
| 水面格子 `SURFACE=32` | 沒有理由；波浪測試說至少要 64 格 | 32 對 48／64 | 要 GPU |
| 搜尋的設定（控制組四分之一、CMA 四成、模型池大小、基因步長） | 沒有理由 | 多個種子比較；模型每輪報「留一輪預測」的排名相關 | 模型的檢查可在處理器上做，還沒做；多種子要 GPU |

## 已經用數據回答的兩件

**1. 排名有多依賴 `HALF` 與 `STEEP`**（`experiments/field/sense3.py`，存檔 3,675 台，500 次，不花錢；用的是存檔的起步讀數）。十個數字同時各乘上 1/1.5 到 1.5 之間的隨機倍數：

- 每個起點內全體設計的排名幾乎不變：等級相關的中位數 0.98–0.995，最差的 5 % 也有 0.93 以上。
- 「各起點最好的那一台」不穩：維持第一的比例從 hawkmoth 2 %、manta 19 %、butterfly 27 % 到 bat 81 %；一個起點會換出 4–20 台不同的第一名。只擾動 1.2 倍時 hawkmoth 仍只有 10 %。
- 全體最好的一台所在的起點：59 % 留在 hawkmoth，其餘換到 alcid 或 bat。

結論：公式的數字對「大致誰好誰壞」影響小，對「誰是第一」影響大。以後報各起點的結果要報前幾名的一群，不報單一一台；拿單一「最好的一台」去做後續量測（出水、姿態、確認）是在放大一個任意的選擇。

**2. 停止規則的誤判率**（編的 12 拍序列各 2,000–4,000 條，容許 5 %）：

| 留下至少幾拍 | 永遠每拍掉 2 % 的被當成穩定 | 只是亂跳（30 %）的被當成穩定 | 真的會穩定的被放行 | 放行在第幾拍 | 偏高 |
|---|---|---|---|---|---|
| 3 | 72 % | 15 % | 100 % | 8 | +2.9 % |
| 4 | 12 % | 10 % | 99 % | 8 | +2.1 % |
| 5（採用） | 0.1 % | 6 % | 96 % | 10 | +1.4 % |
| 6 | 0 % | 3 % | 90 % | 12 | +1.2 % |

原本想用的「截在標準誤最小處」的規則，在平滑收斂的序列上一律截在最後，判成沒穩定，不能用；改成「從哪一拍起後面都不動」並要求留下的至少占一半。
用這次 48 格 9 台加 jellyfish 每兩拍的升力試：9 台判穩定、jellyfish 判不穩定，與肉眼一致。這只是 10 台、每台 5 個點，不算驗證。

**3. 搜尋對對照組，加上區間**（`experiments/field/audit3.py`，存檔的起步讀數，各起點內重抽 2,000 次；一個種子，區間只反映抽到哪些設計）：

- 全體：中位數差 +0.056（+0.046 到 +0.066），前一成差 +0.050（+0.039 到 +0.064）。
- 分起點看，中位數的區間在 0 以上的是 11 個裡 7 個，前一成是 9 個；沒有一個在 0 以下。jellyfish、dragonfly、flyingfish、manta 四個起點分不出搜尋比對照好。

**4. 最好的設計有多少卡在基因的上下限**（同一支程式）：各起點分數前一成的設計裡，

- DelFly 100 % 在剛度的極限、50 % 在空中拍頻的極限；alcid 100 % 在面密度的極限；rotor 67 % 在水中拍頻的極限。
- 全體平均只有 2–3 % 在極限上，前一成是 8–9 %。

這幾個起點「最好的設計」是極限選出來的，不是流場選出來的。極限是我用「幾步」訂的，沒有物理依據；該換成材料與致動器的實際範圍。

**5. 替代模型準不準**（`audit3.py DIR upto=R`：用第 R 輪以前的設計學，預測之後的；存檔的起步讀數）：

- 所有設計一起看，模型預測的總分與實際的等級相關是 0.60–0.81（中位數 0.67），但「離已知最好的設計多近」這個不用學的指標也有 0.60。高相關主要來自分得出對照組和搜尋組。
- 只看搜尋自己出的設計：第 8、12、16 輪切開，等級相關的中位數是 +0.05、+0.25、+0.40；實際最好的一成裡，被模型排進它自己前一成的是 0–6 %（隨便猜是 10 %）。
- 限制：被評估的設計本來就是模型挑過的，範圍被壓窄會讓相關變低；模型評為差而沒算的設計不在裡面。所以這不能證明模型沒用，只能說沒有證據顯示它挑得出好設計。

## 方法上憑感覺的

- **搜尋勝過對照組**：一個種子、一輪，中位數 0.418 對 0.328，沒有信賴區間，而且用的是起步讀數。現在不能算成立。
- **替代模型**：3D 的模型從來沒有報過留出資料的預測誤差或排名相關；存檔裡最好的一台是 CMA 找到的，不是模型。
- **存檔的格子**：72 格重讀時 51 台裡 25 台換了格，格子分不開設計。
- **分數沒有誤差**：每台一次計算，沒有重複，讀數低於 1 % 的差分不出來。
- **判準事後改**：姿態 A2、A8，出水 S1、S6、P2 都是失敗後改量法再訂新判準（都有記錄）；事前在處理器上先對過的只有少數。

## 效率

- 12 月約 44.4 美元。子代理把預算表裡整列標「作廢」或「沒再用」的加起來約 23 美元，連部分作廢約 25 美元，**約 57 %**；自己訂的上限是 20 %。（我沒有逐列重算這個總和。）加上這次，第一輪搜尋的 3.74 美元的分數也都是起步讀數。
- 同一批設計重算了五次（body 演算法、剛度上限、彈性力…），每次都是因為上游改了而原始序列沒存。
- 每個沙盒重付一次編譯與已知答案；小批次時六到八成時間花在薄殼而不是流場；批次有沒有餵滿沒有記錄。

## 改善的順序

1. 先做一次收斂量測，把拍數、步長、格子一次定下來，並驗證停止規則（要 GPU）。這一步之前不再跑搜尋。
2. 評分接上動態停止；每輪抽幾台用兩倍拍數、一半步長對照，比值印在紀錄裡。
3. 結果報「前幾名的一群」與誤差，不報單一最好的一台。
4. 搜尋對對照組用三個以上種子重做，報區間；模型每輪報留出資料的排名相關，不如 CMA 就拿掉。
5. 花錢前的關卡：處理器上先重現對照與步長一致性；原始逐拍序列存下來，上游改了不必重算。
6. 一個長沙盒做完一批事，編譯一次，批次餵滿。

## 2026-12-26 晚上做完與沒做完的

做完（都在處理器上，測試與突變在 `tests/test_evolve3.py`、`tools/mutate.py`）：

- 備份：三個分支推上 GitHub；結果 301 個檔在 Modal 儲存區 `/results_1226`，清單在 `experiments/field/RESULTS_MANIFEST.json`。
- 評分逐拍讀、到穩定才停；每拍與每次讀取的原始數據存下來（`trial3.beat_by_beat`、`kept`；資料夾的 `looks/`）。
- 每輪抽 4 台用一半步長重算，結果記在同一列（`evolve3.AGAIN`、`halved`）；多個種子的搜尋並排比較（`audit3.py DIR DIR ...`）。
- 3D 搜尋接上工作排程：`--trainer field3`，一輪一個檢查點，可暫停、可從檢查點續跑（`adapters.trainers.field.Field3Trainer`）。
- 3D 六組測試與常數表檢查加進自動檢查（`.github/workflows/checks.yml` 的 `field`）。推上去之後沒看到它跑起來的紀錄，還沒確認。
- 常數表自動產生（`docs/index/FIELD_CONSTANTS.md`，101 個；沒有理由的 76 個，只准減少）。

沒做完，以及原因：

- **已知答案加文獻的拍翼實測**：更正先前的說法，已知答案裡本來就有實測的來回平板（兩組，升力在實測的 0.85–1.15 倍內）、半球、弧面與天蛾，不是只有天蛾一個數字。
  還缺的是繞軸旋轉的翼（文獻最多的一類）與步長收斂；前者要新寫一個算例並在 GPU 上過，這次沒有寫。
- **基因上下限的物理依據**：查到的是問題比上下限大。把每台設計的彎曲剛度與面密度換算成「一片均質平板需要的材料指標 E/ρ³」，
  十一個起點本身就在 190 到 79 萬之間，而碳纖維約 24、輕木約 900；jellyfish 是 79 萬。真的翅膀靠翅脈與皺褶，不能用均質平板比，
  但這表示「剛度與重量各自獨立可調」這個設定讓搜尋可以拿到又輕又硬的翼而不付代價（alcid 最好的一成全在最輕的極限，DelFly 全在最軟的極限）。
  要定出物理範圍需要實測的翅膀剛度對質量的數據，這次沒有查，所以沒有改基因。
- **放開姿態、評分改成給方向或目標**：沒有開始。求解器的身體目前只能平移（`flow3.h` 的 `body_step`），要加轉動得改核心：
  身體的角速度與轉動慣量、每片翼根跟著轉、鏡像對稱的處理，GPU 與處理器兩邊都要改並重過已知答案。
  而且沒有控制的話「給方向」沒有意義：基因要先有「指令怎麼改變拍動」的部分。這兩件是下一步的主體。
- 主套件的檢查：`test_ppo` 過（1 項略過）；`test_physics` 在這台機器上有 1 項逐位元相同的檢查差 2.3e-13，照自動檢查的容許值（1e-12）重跑是過的；`test_search` 需要 GPU，沒有跑。

## 2026-12-30: numbers that were measured once and written in

The user: a median read once of a few starts and then written into the code is as fixed as a typed number, and there are many such;
find them, and have each kind come from the data as the search goes, by a method that fits the kind.

**How many.** `tools/field_numbers.py` counts every number written into the 3D field code that could have been chosen (not 0, 1, 2, -1 or
a half, not a subscript, a shape, a power): 1,623, of which 260 stand in 88 module-level constants (`docs/index/FIELD_CONSTANTS.md` tables
those, a dictionary as one), 1,291 inside 350 functions and 72 in the three kernels.  A lower bound: a 1 that was chosen (a machine has to
carry once its weight) is not counted.  `field_numbers.py kinds` gives each a kind by where it stands; 433 are placed by their own place,
1,190 so far only by their file.

**The kinds, and what each is to be set by.**

| kind | what | set by |
|---|---|---|
| score | a scale by which readings are made into one worth | the rows read so far, every round (done, below) |
| read | how long something is run and read, when it counts as settled | a stopping rule on the series itself |
| bar | how far two numbers may stand apart and count as the same | what a run made twice with a nudge differs by |
| nudge | how hard a machine is pushed or told | the machine's own answer over its own scatter |
| search | how the search spends its designs | what each choice has brought so far |
| numeric | grids, steps, caps, fitted factors | held against a finer run or a known answer as the search goes |
| physical | what machines and world are taken to be | not a statistic: the ranking is read again with it changed |
| given | guards, units, seeds, pictures | nothing to decide |

**Score: done.**  `worth3.worth` is the geometric mean of x / (1 + x), x a reading over its half to a power.  Four halves are the world's
(carry its weight, pull its weight, stay aloft, leave the water) and stand.  The other eight (`worth3.SCALED`) now count half at the
median of all rows read so far (`worth3.set_by`; `evolve3.Search.rescale` before a round, and again with the round's rows, after which
every row has its worth anew, so that no worth is held beside one made by other halves; each round's halves are kept in `state.json`).
Three ways were held against each other on round 0 of 2026-12-28 (168 rows, `tools/worth_scales.py`):

| halves | ranking against the written ones' (Spearman) | ranking from a fresh draw of the rows against that from all | best ten keep seven |
|---|---|---|---|
| as written | 1.000 | 1.0000 | 1.00 |
| the rows' medians | 0.990 | 0.9996 | 1.00 |
| none: a reading counts its place among the rows | 0.975 | 0.9951 | 0.97 |

The medians were taken: they change the ranking least, move least with the rows drawn, and keep the form.  Two written halves stood ten
times off what designs have (`lift_watt` 0.3 against a median of 0.029, `metre` 0.05 against 0.49; `steer` 0.2365 against 0.064), so
those numbers stood on the flat of their curve and hardly told designs apart.  On eight made-up landscapes the search stands as far ahead
of its control with its halves by the rows as with them written (last best over the control's best 1.61 and 1.63, both judged by the
written halves; `tools/search_fair.py`).  `DYTISCIDAE_SCALES_BY_ROWS=0`: as before.  **A row's worth is not comparable across this date**;
its readings are.  Not looked at: `STEEP` (how steeply a number counts at its half) is typed still; `evolve3.HALVES`, by which the
search's model scales its five inputs, is the written halves still.
