# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Đức Huân · **MSSV:** 2A202603690 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gpt-4o`, `MODEL_FAST=gpt-4o-mini` (giá dùng để tính: 2.50 / 10 và 0.15 / 0.60 USD per 1M token vào / ra, đặt qua biến `PRICE_*` lúc chạy)

> Lab dùng OpenAI thay cho Claude (không có key Anthropic). Mọi số liệu dưới đây lấy từ một lần chạy, có cache, trong `out/`.

## 0. Đọc repo (mục 0.1)

1. **Công bằng:** cả 6 hệ thống đều gọi chung `llm.chat()` và `flat_rag.generate()`: cùng `ANSWER_SYSTEM`, cùng `MODEL_STRONG`, cùng `max_tokens=500`. Chỉ phần *context* là khác nhau. Token được đếm theo từng thread (`threading.local`). `llm.imap` reset bộ đếm trong mỗi worker, rồi `_merge` cộng vào bộ đếm của thread cha (có khoá `_lock`). Khi gặp cache hit, hệ thống vẫn cộng token và replay độ trễ gốc. `run_one` reset bộ đếm trước khi gọi judge, nên chi phí judge không bị tính cho hệ thống.
2. **Metadata trang:** `url, title, section, prev, next, links, symbols`. `section` được dùng cho dedup khác section (Part 4) và cạnh `IN_SECTION`. `next` được dùng cho cạnh `NEXT` và tool `follow_links`. `links` được dùng cho `LINKS_TO` và `follow_links`. `symbols` được dùng cho `MENTIONS`/`MEMBER_OF` (Part 5) và để làm seed cho GraphRAG (Part 6).
   *Lỗi đã sửa:* `crawl.read_page` lấy slug bằng `rsplit("/")`, nên trên Windows slug thành cả đường dẫn. Đã đổi sang `Path(path).stem`.
3. **Loại câu:** single_hop 13, multi_hop 4, cross_component 3, aggregation 2, unanswerable 2, conflict 1. Dự đoán ban đầu: flat sẽ thua ở multi_hop, cross_component và conflict.

## 1. Khám phá corpus

| Section | timeline-js | timeline-react | examples | features | installing | basics | best-practices | integrations | about | graph-nexus | site |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Số trang | 24 | 21 | 13 | 12 | 10 | 8 | 7 | 6 | 5 | 3 | 1 |

Tổng 110 trang, 443 612 ký tự. Trang dài nhất là `graph-nexus-timeline-js-api` (41 246 ký tự), ngắn nhất là `examples-teammessages` (105). Có **16 cặp gần trùng** (Jaccard shingle 5 từ ≥ 0.5, khác section), tất cả đều là `timeline-js-*` ↔ `timeline-react-*` (J từ 0.52 đến 0.98). Có 266 symbol nhưng chỉ 34 trang có symbol; nhiều nhất là `Chart.load` (12 trang), `Chart.layout` (10), `Chart.foreground` (8).

Điều làm retrieval theo chunk khó: khoảng 40% corpus là hai bộ Timeline gần như giống nhau, nên top‑k dễ bị lấp đầy bởi hai bản sao của cùng một đoạn. Một câu trả lời thường nằm rải ở nhiều trang (combos + layout‑basics + performance). Có mâu thuẫn thật về PDF export: `features-pdf-export` ghi "Dependencies: None", còn `about-security` ghi "requires importing PDFKit". Các trang API rất dài (19–41k ký tự).

## 2. Chunking, BM25, flat RAG

Heading chunking tạo 808 chunk (median 386 ký tự); fixed chunking tạo 499 chunk 1200 ký tự. Đo trên 23 câu có gold page:

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| q01 WebGL support | integrations-webgl | 1/1 | 1/1 |
| q09 open combos + map mode | basics-map-mode, basics-combos | 1/2 | 1/2 |
| q10 3D + map mode | features-3d-view, basics-map-mode | 1/2 | 1/2 |
| q11 PDF third-party | pdf-export, about-security, third-party-libraries | **2/3** | **3/3** |
| q18 deprecation | deprecation-process, installing-upgrading | 1/2 | 1/2 |
| q23 combos + performance | performance, combos, layout-basics | 3/3 | 3/3 |
| **23 câu** | | recall 0.92 | recall 0.93 |

Trên corpus này, hai cách chunking gần như ngang nhau; khác biệt duy nhất là q11. Breadcrumb `Title > H2 > H3` đưa tên trang và tên mục vào từng chunk, nên một đoạn ngắn như "None. The PDF writer is built into Nexus" vẫn khớp được từ "PDF export". Tokenizer tách `GraphNexus.webGLSupport` thành `graphnexus.webglsupport`, `webglsupport`, `web`, `gl`, `support`, nên câu hỏi viết bằng chữ thường ("WebGL support") vẫn khớp đúng tên API.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 | 1 | answer | judge thấy đủ ngay bước 1 |
| q07 | 2 | search("centrality measures that ignore link dir…") → answer | đủ sau 1 lần search thêm |
| q25 (unanswerable) | 4 | search("install Nexus in Svelte application") ×4 | hết `max_steps` → "The documentation does not cover this." ✅ |

Kết quả trên 25 câu: 21 câu dừng vì đủ thông tin, 4 câu (q02, q12, q24, q25) dừng vì hết `max_steps`. **Judge không dùng `follow_links` hay `open_page` lần nào.** gpt-4o-mini chỉ chọn `search` và còn lặp lại đúng câu truy vấn cũ dù prompt đã cấm. Tôi đã sửa `search` trong vòng lặp để tìm sâu hơn và lấy 4 chunk *mới*. Hệ quả: lặp cùng truy vấn vẫn thêm được evidence, nên điều kiện dừng "kẹt" không kích hoạt ở q02 và q25.

Chi phí so với flat: trung bình **2.7 lời gọi so với 1.0**, **3179 so với 1000 token vào**, độ trễ 4.51 s so với 2.04 s. Câu tốn nhất là q24: 5 lời gọi, 10 154 token. Vì judge dùng gpt-4o-mini, chi phí mỗi câu chỉ tăng từ $0.0031 lên $0.0037.

## 4. Compiled wiki

- Lần build đầu **không** phát hiện được mâu thuẫn PDF. Bước related‑facts có sẵn chỉ dùng một truy vấn BM25 cho cả topic, nên bị chính các fact thành viên lấn át và chỉ còn khoảng 9 related fact. Tôi viết thêm `related_facts()`: chạy một truy vấn BM25 cho **mỗi** fact thành viên và chuẩn hoá điểm theo điểm cao nhất của truy vấn đó. Sau khi build lại, `_lint.md` có:
  `- **export**: CONFLICT: "PDF export needs no dependency" [graph-nexus-api] vs "Nexus requires extra dependencies for map mode and PDF export" [graph-nexus-installing-using-graph-nexus-with-webpack].`
  Đối chiếu trang gốc: `webpack.md:144` "Nexus also includes extra dependencies for map mode and PDF export" là đúng, và `pdf-export.md` "Dependencies — None. The PDF writer is built into Nexus" cũng đúng. **Nhưng trích dẫn `[graph-nexus-api]` là sai:** trang API không có câu này. gpt-4o-mini đã chép nguyên câu ví dụ trong `NOTES_SYSTEM` ("write \"PDF export needs no dependency\"") thành fact cho 3 trang. Dòng CONFLICT cũng không nêu tên PDFKit.
- Có 12 dòng CONFLICT nhưng chỉ khoảng 2 dòng là mâu thuẫn thật (cùng chuyện PDF). Còn lại là dương tính giả: danh sách liệt kê thiếu, so Nexus với Timeline (hai sản phẩm khác nhau), hoặc cả câu "no inherent disagreements" cũng bị gắn nhãn CONFLICT.
- Chi phí index wiki: **132 lời gọi** (110 fast + 22 strong), 196 245 token vào / 32 889 token ra, 394 s, **$0.317**.

## 5. Knowledge graph

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Page / Section / Symbol / Object | 110 / 11 / 266 / 11 | deterministic |
| MENTIONS / LINKS_TO / MEMBER_OF / IN_SECTION / NEXT | 434 / 347 / 256 / 110 / 95 | deterministic |
| Thực thể llm (Feature 187, Option 169, Component 116, Value 113, Method 94, Library 44, Event 31, Mode 23) | 777 | llm |
| CONFIGURED_BY / PART_OF / REQUIRES / DEFAULT_IS | 324 / 294 / 160 / 104 | llm |
| INCOMPATIBLE_WITH / ALTERNATIVE_TO / REPLACED_BY / IGNORES | 51 / 41 / 21 / 19 | llm |
| MENTIONED_IN / RELATED | 1330 / 924 | derived |
| **Tổng** | **1175 node / 4510 cạnh** (khi chạy `--no-llm`: 398 / 1398) | |

- Có 1034 triple thô. Bị loại: **sai ontology 1.8%** (19), **sai evidence 0.3%** (3). Index graph: 110 lời gọi gpt-4o, 123 117 token vào / 65 391 token ra, **$0.962**.
- 3 triple hữu ích: `view3d -[INCOMPATIBLE_WITH]-> map mode` ("`view3d` is ignored while a map is shown", dùng cho q10); `PDF export -[REQUIRES]-> PDFKit` (about-security, một phía của q11); `aggregate links -[IGNORES]-> chart.serialize` (dùng cho q16).
- Triple sai lọt bộ lọc: `map mode -[ALTERNATIVE_TO]-> 3D view` với evidence "Check out the Events story to see events in action." Câu này có thật trên trang nên `evidence_ok` cho qua, vì bộ lọc chỉ kiểm tra *trích dẫn có tồn tại*, không kiểm tra *trích dẫn có chứng minh quan hệ* (head và tail không hề xuất hiện trong câu đó). Ngoài ra, chiều của PART_OF thường bị đảo, ví dụ `Advanced node styles -[PART_OF]-> Profile cards`.

## 6. GraphRAG

- **q11:** seed gồm `ent:pdf export`, `ent:nexus` và 3 trang BM25. Subgraph có 225 node / 474 cạnh, chạm 58 trang, trong đó có đủ 3 gold page. Context gồm 6 passage (security, third-party-libraries, architecture, pdf-export…) cộng các trang mà fact llm trích dẫn. Flat top‑6 cũng có đủ 3 gold page. Dù vậy, cả hai đều trả lời một phía ("requires PDFKit"), chỉ được 0.5 điểm; graph còn bỏ qua fact "no dependency".
- **Bỏ hub cut-off** (tạm đặt `HUB_DEGREE=10**9` ngay trong tiến trình, rồi khôi phục về 40): số node tăng từ 225 lên 542 (q11), 302 lên 809 (q10), 227 lên 638 (q06). Context lại **giống hệt** (cùng 2682 / 2116 / 2627 token), câu trả lời và điểm không đổi. Lý do: textualize chỉ giữ top‑40 fact theo `_edge_score`, nên phần mở rộng thêm qua hub toàn là cạnh điểm thấp. Hub cut-off chủ yếu giúp tiết kiệm thời gian tính, không làm đổi chất lượng ở bước MAX_FACTS.
- **q10:** context có cả fact đúng lẫn passage "Map mode is always 2D", nhưng fact sai `ALTERNATIVE_TO` xếp hạng cao nhất. gpt-4o trả lời "The documentation does not cover this."

## 7. Benchmark

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 20% | 0% | 2.60 | 1.0 | 52 / 76 | 0.0009 | 0 |
| flat | 94% | 93% | 2.04 | 1.0 | 1000 / 58 | 0.0031 | 0 |
| agentic | 92% | 92% | 4.51 | 2.7 | 3179 / 105 | 0.0037 | 0 |
| wiki | 58% | 86% | 1.48 | 1.0 | 1033 / 29 | 0.0029 | 0 |
| graph | 86% | 87% | 2.56 | 1.0 | 2644 / 49 | 0.0071 | 0 |
| hybrid | 88% | 98% | 1.99 | 1.0 | 2727 / 58 | 0.0074 | 0 |

**Accuracy "nghiêm"** (câu trả lời chỉ gồm "The documentation does not cover this." cho câu có đáp án thì tính 0): flat 90%, agentic 92%, hybrid 88%, graph 74%, wiki **26%**, closed_book 20%. Lý do cần chỉ số này: judge gpt-4o đã chấm **1.0 cho 12 lần từ chối như vậy** (wiki 8 lần, graph 3 lần, flat 1 lần).

1. **Hệ thống thắng theo loại câu:**
   - single_hop: flat 100%.
   - multi_hop: agentic 100%. Ví dụ q18: agentic dừng ngay bước 1 với 4 chunk, đạt 1.0; flat với 6 chunk chỉ được 0.5. Chênh lệch ở câu này do context khác và sinh câu trả lời khác, không nhờ vòng lặp.
   - aggregation: agentic 100%. Ví dụ q07: agentic search riêng "measures that ignore link direction" nên tìm ra betweenness; flat, graph và hybrid đều thiếu betweenness, chỉ 0.5.
   - cross_component: flat 100%. Ví dụ q14: agentic, graph, hybrid và wiki đều trả lời "does not cover", trong khi flat trả lời đúng "mọi thay đổi áp dụng như nhau".
   - conflict q11: wiki 1.0, nhưng đó là câu từ chối được judge chấm đúng; không hệ thống nào thực sự nêu ra mâu thuẫn.
   - Bonus "graph/hybrid thắng flat ≥ 15 điểm % trên 8 câu khó": **không đạt.** Theo judge: flat 87.5%, hybrid 75.0%, graph 68.8%. Theo cách chấm nghiêm: flat 75.0%, hybrid 75.0%, graph 56.2%.
   - Bootstrap ghép cặp, 1000 lần lấy mẫu lại 25 câu: graph − flat = −8 điểm, CI [−18, 0]; hybrid − flat = −6, CI [−16, +4]; agentic − flat = −2, CI [−12, +8]; wiki − flat = −36, CI [−54, −20]. Với 25 câu, chỉ có hai khác biệt chắc chắn: flat hơn closed_book và wiki thua flat.
2. **Recall có giải thích được accuracy không:** chỉ một phần. Hybrid có recall cao nhất (98%) nhưng accuracy thấp hơn flat. Có 25 trường hợp recall = 100% mà điểm < 1, ví dụ q14 (agentic, graph, hybrid đủ gold nhưng vẫn từ chối), q11 (đủ 3/3 gold nhưng chỉ nêu một phía) và q07 (thiếu betweenness). Recall của graph còn hơi bị thổi phồng: mọi trang được fact llm trích dẫn đều được tính, có câu lên tới 25 trang.
3. **Điểm hoà vốn:** N* = chi phí index ÷ (chi phí mỗi câu của baseline − chi phí mỗi câu của hệ thống).
   - wiki: rẻ hơn flat $0.0002/câu, nên cần **≈1550 câu** để hoà vốn; so với agentic thì **≈368 câu**. Nhưng wiki kém hơn 36 điểm accuracy, nên hoà vốn về chi phí không có nhiều ý nghĩa.
   - graph và hybrid: **không bao giờ hoà vốn**, vì mỗi câu đắt hơn flat ($0.0071–0.0074 so với $0.0031) do context dài gấp khoảng 2.6 lần.
4. **Kiểm tra tay 5 câu** (`out/notes/manual_judge_check.md`: q09 wiki, q07 hybrid, q12 graph, q18 wiki, q11 wiki): đồng ý với judge **4/5**. Đồng ý ở q09 (0), q07 (0.5, thiếu betweenness), q12 (1) và q18 (0.5, thiếu ý "chỉ ở bản major sau" và "major ~1 lần/năm"). Không đồng ý ở q11 wiki: câu trả lời chỉ là từ chối, không nêu mâu thuẫn PDF, nên đáng 0 chứ không phải 1.0. Thiên lệch có thể có: judge cùng model với generator (gpt-4o) và đã chấm sai có hệ thống các câu từ chối. Quy tắc riêng cho câu unanswerable có vẻ bị áp dụng cho cả câu có đáp án, ví dụ q11 wiki được chấm 1.0 với lý do "correctly … does not cover". Judge cũng chấm nhẹ tay câu "đoán đúng", ví dụ closed_book q10 được 1.0 chỉ vì đoán "No".

**Giới hạn:** chỉ có 25 câu và chạy 1 lần (cache giữ cố định câu trả lời, không đo được độ dao động); judge và generator cùng model; giá token là giá công bố của OpenAI. Tổng chi phí LLM của cả lab ước tính khoảng **$2.5**: 643 lời gọi, 750k token vào / 137k token ra, gồm index wiki $0.32, index graph $0.96, community summaries $0.17, các hệ thống trong benchmark khoảng $0.63, cùng judge và các lần chạy thử. Bonus Global summaries (Louvain → 25 cộng đồng ≥ 3 node, 25 lời gọi, $0.17): trên 6 câu aggregation và multi_hop, global mode được 3.0/6 điểm, thua graph (4.5/6) và flat (5.0/6). Ở q07, q17 và q06, các bản tóm tắt cộng đồng làm mất chi tiết cần thiết.

## 8. Khuyến nghị

*"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG (heading chunks + BM25), cộng agentic loop cho câu nhiều phần**, vì đó là cấu hình rẻ nhất mà chưa hệ thống nào vượt được một cách có ý nghĩa thống kê."*

Flat đạt 90–94% với chi phí $0.0031/câu và 1 lời gọi. Không hệ thống nào khác hơn flat với CI loại trừ 0. Agentic chỉ đắt hơn 20%/câu nhờ judge dùng model rẻ, và thắng ở aggregation/multi_hop (q07, q18). Graph và hybrid tốn gấp 2.3–2.4 lần mỗi câu, cộng $0.96 tiền index, mà không bao giờ hoà vốn. Wiki đã biên dịch làm mất chi tiết (accuracy nghiêm chỉ 26%) và còn bịa nguồn. Graph chỉ đáng đầu tư khi có bộ lọc evidence chặt hơn (kiểm tra head/tail có trong câu trích) và nhiều câu dạng mâu thuẫn hoặc cross‑component hơn. Trên benchmark này, lợi thế của graph chưa xuất hiện.
