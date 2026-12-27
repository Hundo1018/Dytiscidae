# 在 Modal 上跑 F2D：量到的速度、價格與踩過的問題

2026-12-21。工作區 `hundo1018`，環境 `Dytiscidae`，app `dytiscidae-field`，volume `dytiscidae-field`（`code/`、`out/`）。
分工（使用者，12-21）：Modal 只跑搜尋；查問題、檢查、影片在筆電。

## 各 GPU 的成本（`f2d.py` 一次模擬 = 512×480 格、20 週期；批次 ≥ 96）

時價取自使用者 12-21 貼的價目表，另加 1 核心與 4 GiB 記憶體。「每千次」= 每 1,000 次模擬的美元。

| GPU | 每次模擬（秒） | 每小時（美元） | 每千次（美元） |
|---|---|---|---|
| RTX PRO 6000 | 0.73 | 3.47 | **0.70** |
| A10 | 2.91 | 1.07 | 0.86 |
| L40S | 1.55 | 2.07 | 0.89 |
| T4 | 5.66 | 0.62 | 0.97 |
| A100 40 GB | 1.81 | 2.27 | 1.14 |
| H100 | 1.03 | 4.37 | 1.25 |
| A100 80 GB | 1.77 | 2.77 | 1.36 |
| H200 | 1.02 | 5.07 | 1.44 |
| B200 | 0.73 | 7.57 | 1.53 |
| B300 | 0.70 | 9.07 | 1.76 |

L4 沒量到（`Sandbox.create` 不返回）。RTX PRO 6000 在批次 24 是 0.80 秒，所以每一輪要把批次餵滿：
`run_many` 把所有種子、兩組的設計合成一批（4 種子 × 2 組 × 每輪 8 個 = 64 個設計）。

實跑（`results/f2d_g/`，1,920 個設計、3,284 次模擬）：續跑段 2,202 次模擬 1,615 秒，每次 0.73 秒，與上表一致。
三段合計約 2.5 美元（含一次失敗的重啟），每千個設計約 1.30 美元；第一輪（`f2d_e`，A10 × 8，每個設計固定 3 次模擬）是 2.68 美元。
兩輪的流速上限不同（0.4 對 1.2），不是同一件工作的比較。

## 踩過的問題

1. **上傳後 40 秒內啟動的 sandbox 會掛到舊檔。** `f2d_f_mixed` 8 個工作有 7 個跑到舊程式。每個工作先比對
   `f2d.py` 的 sha256 前 12 碼，不符就不跑；上傳後等 50 秒再啟動。
2. **`run_many` 的多執行緒取點在 Modal 上失敗兩次，原因沒查到。** 第一次在第一個 Kriging 回合印總結時
   `KeyError: 'score'`（已寫出的每一筆都有分數）；第二次 60 秒內無訊息結束。同樣的資料在筆電（3060）與雲端容器重現不出來。
   改成逐一取點（`F2D_THREADS` 預設 1，每輪多約 2 秒）後跑完。要再開多執行緒，先在 Modal 的 CPU 容器上重現。
3. 指令裡 `mkdir && (loop) & cd …` 會讓 `cd` 與前面並行；用 `;` 分開。
4. `modal_exec_*` 一次呼叫上限 90 秒：建 image 用 `modal-image-build`，建 sandbox 放在執行緒裡加逾時。
5. 新流程先在筆電用同樣的設定（種子數、起始筆數、執行緒數）跑過第一個轉折點，再送上計費的機器。

## 2026-12-22：啟動方式（寫下來，之前只記了踩過的問題）

- Image：`im-bkYAqk1x2t6sKVwrWSHMLf`（`python:3.12-slim` + torch 2.9.1 cu128 + warp-lang 1.20.1 + numpy + scipy），用 `modal-image-build` 建。
- 上傳：`modal-volume-url upload dytiscidae-field /code --archive` 取得網址，`tar -czf - -C dir . | curl -X PUT --data-binary @- URL`；上傳後等 50 秒。
- 啟動：`modal.Sandbox.create("bash", "-c", cmd, image=Image.from_id(...), gpu="RTX-PRO-6000", volumes={"/v": vol}, timeout=秒, app=App.lookup("dytiscidae-field"))`，
  放在執行緒裡等 60 秒。`timeout` 就是花費上限（每小時 3.47 美元）。
- 看進度：`Sandbox.from_id(id).exec("bash", "-c", "tail ...")` 讀 `/v/out/...` 的 log；`modal volume get` 要等沙盒結束才看得到檔案。
- 每個指令帶 `--code <sha12>`，檔案不符就不跑（`cross2d.py`、`cross2d_search.py`、`f3d_search.py`、`cross2d_control.py` 都有）。

再踩到的：

6. **輸出接 `grep | tee` 會整段緩衝**，跑完才寫出，中途看不到。直接 `> file 2>&1`。
7. **第一次用到的 warp 核心要編譯 3–4 分鐘**（`f3d.py` 的固體核心），計費照算。之後同一個沙盒內不再編譯；跨沙盒沒有快取。
8. `modal-poll` 對 image 會吐出整份建置紀錄，只取 `status`。

9. **上傳的那一包要當成那一包試過**（2026-12-27）：從 `git archive` 解開的資料夾裡啟動一次再上傳。這次第一次啟動 18 秒就停，因為已知答案要讀的
   `experiments/flapper/px/pz_kin_G-*.json` 不在 `dytiscidae/` 和 `experiments/field/` 裡。那一包要有：這兩個資料夾、這三個檔、`experiments/field/COMMIT`（commit 的雜湊，`made()` 讀它）。
10. **建機器的行程每個只能有一條矩陣運算的執行緒**（2026-12-27）：沙盒看得到 24 個處理器而配額是 8 個，16 個行程各開 24 條，7 分鐘沒有一批送上顯示卡。
    `trial3.ready()` 現在會自己設 `OPENBLAS_NUM_THREADS=1` 重新啟動；啟動後第一分鐘看一下 `nvidia-smi` 的使用率，是 0 就有問題。
11. **付費前先讓機器「聽不見」飛一次**（2026-12-27）：`draw_flown.py fly OUT.npz hawkmoth@0:-1.5,bat@0:1.5 cells=12 heed=0`，
    兩台的「聽指令」都要是 0.0（不是接近 0）。第二輪搜尋的評分沒有做這個對照，把漂移算成了聽指令（`PREREG_RUN2.md`）。
    飛行評分會把整個計算的狀態存一份再放回去（`evaluate3.Kept`），卡上的記憶體用量約多一倍；這在卡上還沒跑過。

## 2026-12-22 量到的成本（RTX PRO 6000）

| 工作 | 量到的 | 換算 |
|---|---|---|
| F3D 一次模擬（192×96×96、10 週期，並排 48 個） | 4.1 秒，每秒 52 億格更新，21 GB | 每次 0.004 美元；一個設計 1–4 次 |
| cross2d 一個設計（舊量法 25 個週期，階梯 1→2，批次 96） | 3.8 秒 | 每個設計 0.0037 美元；筆電（3060）是 16 秒 |
