"""
Prompt cho luồng micro-content video & quiz từ slide chương:
  - ``outline_suggestion``: tách bộ slide thành các nội dung 2–4 phút + chọn LO chính
  - ``video_script_generation`` / ``video_script_verification`` / ``video_script_regeneration``:
    sinh kịch bản từng cảnh bám slide theo chính sách (b) (§8.6) và ngôn ngữ (§8.1)
  - ``micro_quiz_generation`` / ``micro_quiz_verification`` / ``micro_quiz_regeneration``:
    sinh câu hỏi củng cố bám đúng phạm vi trang slide & kịch bản của bài micro-content
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from worker.prompts._common import SOURCE_LANGUAGE, Prompt, excerpts, json_system
from worker.prompts.curriculum_quiz import _KINDS
from worker.services.manim_generator import format_template_catalog_for_prompt


def outline_suggestion(
    *,
    course_title: str,
    document_title: str,
    chapter_code: str | None,
    total_pages: int,
    page_summaries: Sequence[dict[str, Any]],
    candidate_los: Sequence[dict[str, Any]],
) -> Prompt:
    lo_lines: list[str] = []
    for lo in candidate_los:
        preferred_tag = " [ƯU TIÊN - LO của chương này]" if lo.get("preferred") else ""
        en_part = f" ({lo['statement_en']})" if lo.get("statement_en") else ""
        lo_lines.append(
            f"- lo_id={lo['lo_id']} | {lo['code']}{preferred_tag}: {lo['statement_vi']}{en_part}"
        )
    los_block = "\n".join(lo_lines) if lo_lines else "(học phần chưa có LO lá nào)"

    total_chars = sum(int(p.get("char_count", 0)) for p in page_summaries)
    page_lines: list[str] = []
    for page in page_summaries:
        pno = page["page_number"]
        heading = page.get("heading") or ""
        snippet = page.get("text_snippet") or "[slide ít chữ / chỉ hình ảnh]"
        chars = page.get("char_count", 0)
        head_str = f" | heading: {heading}" if heading else ""
        role_note = " | GỢI Ý: có thể là trang bìa/kết thúc" if page.get("is_boilerplate") else ""
        page_lines.append(
            f"[Trang {pno}/{total_pages}{head_str} | {chars} ký tự{role_note}]\n{snippet}"
        )
    pages_block = "\n\n".join(page_lines)

    chapter_note = f"Chương: {chapter_code}" if chapter_code else "Chương: (chưa gắn)"
    user = (
        f"Học phần: {course_title}\n"
        f"Tài liệu slide: {document_title} ({chapter_note}, tổng {total_pages} trang, ~{total_chars:,} ký tự chữ)\n\n"
        "Mục tiêu: Tách bộ slide dưới đây thành các nội dung học độc lập (micro-content), "
        "mỗi nội dung tương ứng một video ngắn 1,5–4 phút đủ dày kiến thức cho sinh viên.\n\n"
        "DANH SÁCH LO LÁ CỦA HỌC PHẦN (chọn ĐÚNG MỘT lo_id từ danh sách nếu phù hợp ngữ nghĩa):\n"
        f"{los_block}\n\n"
        "NỘI DUNG TỪNG TRANG SLIDE (1..N):\n"
        f"{pages_block}\n\n"
        "YÊU CẦU BẮT BUỘC:\n"
        "1. Chia theo **dung lượng kiến thức thực tế** (~1.000–2.500 ký tự chữ cho mỗi nội dung, thường gộp "
        "**3–10 trang** liên tiếp nếu slide thưa chữ hoặc nhiều hình ảnh), tổng cộng tối đa 20 nội dung và KHÔNG gối trang, "
        f"KHÔNG lộn ngược thứ tự (page_from <= page_to, trong khoảng 1..{total_pages}). "
        "TUYỆT ĐỐI không cắt vụn thành nhiều phần nhỏ dưới ~450 ký tự chỉ để chia đều số trang.\n"
        "2. **Bỏ qua hoàn toàn trang bìa** (trang mở đầu chỉ có tên môn, tên giảng viên, phòng lab, ngày tháng), "
        "trang mục lục/agenda thuần túy, và trang cảm ơn / hỏi đáp (Thank you / Q&A) cuối bài — không đưa các trang này "
        "vào `page_from..page_to`. Ngược lại, KHÔNG bỏ sót trang kiến thức chính.\n"
        "3. Mỗi nội dung cần:\n"
        "   - `title`: tiêu đề tiếng Việt ngắn gọn, rõ nghĩa khi đứng một mình (<= 100 ký tự).\n"
        "   - `summary`: đúng 1 câu tiếng Việt tóm tắt người học sẽ nắm được gì.\n"
        "   - `page_from`, `page_to`: số nguyên trang bắt đầu/kết thúc.\n"
        "   - `suggested_lo_id`: UUID `lo_id` khớp nhất theo phát biểu LO (ưu tiên LO gắn `[ƯU TIÊN]` nếu phù hợp, "
        "hoặc chọn LO lá gần nhất trong học phần; chỉ trả `null` nếu không có LO nào phù hợp).\n"
        "   - `lo_rationale`: 1 câu ngắn giải thích lý do chọn LO đó (hoặc `null` nếu `suggested_lo_id` là `null`).\n"
        "   - `low_text`: `true` nếu dải trang đó chủ yếu là hình ảnh/sơ đồ/slide ít chữ.\n"
        "   - **Bắt buộc viết tiếng Việt có dấu đầy đủ (chuẩn UTF-8)** cho `title`, `summary`, `lo_rationale`; nếu văn bản trích từ slide/OCR bị mất dấu thì tự khôi phục đúng dấu chính tả tiếng Việt.\n\n"
        "Trả về ĐÚNG JSON theo mẫu:\n"
        '{"sections":[{"title":"...","summary":"...","page_from":2,"page_to":8,'
        '"suggested_lo_id":"...","lo_rationale":"...","low_text":false}]}'
    )
    return Prompt(
        name="micro_outline_suggestion",
        system=json_system(
            "You are a curriculum designer splitting lecture slides into coherent micro-learning video modules."
        ),
        user=user,
    )


def _format_slide_pages(pages: Sequence[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for p in pages:
        pno = p["page_number"]
        cids = p.get("chunk_ids") or []
        cid_str = f" | chunk_ids={','.join(cids)}" if cids else ""
        content = (p.get("content") or "").strip() or "[Trang này chủ yếu là hình ảnh/sơ đồ hoặc không trích được văn bản]"
        blocks.append(f"=== TRANG {pno}{cid_str} ===\n{content}")
    return "\n\n".join(blocks)


def video_script_generation(
    *,
    course_title: str,
    topic_title: str,
    topic_summary: str | None,
    lo_line_text: str | None,
    page_from: int,
    page_to: int,
    pages: Sequence[dict[str, Any]],
    neighbor_topics: Sequence[str],
    low_text: bool = False,
    instructor_prompt: str | None = None,
    min_scenes: int = 4,
    max_scenes: int = 8,
    min_words: int = 40,
    max_words: int = 110,
    language: str = "vi",
) -> Prompt:
    is_en = str(language or "vi").strip().lower().startswith("en")
    neighbor_block = (
        "\n".join(f"- {t}" for t in neighbor_topics)
        if neighbor_topics
        else ("(none)" if is_en else "(không có)")
    )
    if is_en:
        sparse_note = (
            "\nNote: These pages are sparse or visual-heavy; keep scene count concise and stay strictly grounded "
            "in the slide text—do NOT pad with repetitive scenes or invent facts.\n"
            if low_text
            else ""
        )
        lo_block = f"Target LO: {lo_line_text}\n" if lo_line_text else ""
        summary_block = f"Lesson summary: {topic_summary}\n" if topic_summary else ""
        instructor_block = (
            f"ADDITIONAL INSTRUCTOR INSTRUCTIONS (prioritize within the source slides): {instructor_prompt.strip()}\n"
            if instructor_prompt and instructor_prompt.strip()
            else ""
        )
        user = (
            f"Course: {course_title}\n"
            f"Video topic: {topic_title}\n"
            f"{summary_block}{lo_block}{instructor_block}"
            f"Source slide range: page {page_from} to page {page_to}\n"
            f"Other modules in the same deck (do NOT reference 'previous lesson'/'next part' to them):\n{neighbor_block}\n"
            f"{sparse_note}\n"
            "SOURCE SLIDE CONTENT:\n"
            f"{_format_slide_pages(pages)}\n\n"
            "SCRIPT REQUIREMENTS (target duration 1.5–4 minutes):\n"
            f"1. Create **{min_scenes} to {max_scenes} scenes** (`scenes`), scaled naturally to the source content.\n"
            "2. PEDAGOGICAL FLOW & SCENE `role`:\n"
            "   - Assign each scene one valid `role` in (`hook`, `predict`, `reveal`, `explain`, `recap`):\n"
            "     * `hook` (first scene): engaging scenario or curiosity question (skip administrative cover details).\n"
            "     * `predict` (mid-lesson active recall): prompt learners to predict the next step and attach a `checkpoint`.\n"
            "     * `reveal`: show the key algorithmic or data-flow transition (set `manim_template` only if matching the catalog below).\n"
            "     * `explain`: briefly clarify why the result or formula works.\n"
            "     * `recap` (final scene): distill 1 core takeaway connecting smoothly to the follow-up quiz.\n"
            "3. Each scene must contain:\n"
            f"   - `slide_page`: integer in [{page_from}, {page_to}].\n"
            "   - `role`: one of `hook`, `predict`, `reveal`, `explain`, `recap`.\n"
            "   - `title`: concise English title (<= 80 chars).\n"
            "   - `bullets`: 1 to 4 concise English keywords/phrases (<= 10 words each; keep narration details out of bullets).\n"
            f"   - `narration`: natural conversational English using second-person ('we', 'you', 'let's see'), short clear sentences, "
            f"**STRICTLY {min_words} to {max_words} words per scene**, no Markdown (`**`, `` ` ``, `#`), no emoji, no URL.\n"
            "   - `manim_template`: ONLY fill if the scene matches a template below; otherwise `null`:\n"
            f"{format_template_catalog_for_prompt()}\n"
            "4. LANGUAGE RULES:\n"
            "   - **Write 100% in natural conversational English** for ALL `title`, `bullets`, `narration`, and `checkpoint` fields (`question`, `options`, `explanation`).\n"
            "   - Even if the source slides are in Vietnamese, faithfully translate them into clear English without adding new facts or metrics.\n"
            "5. GROUNDING RULES (POLICY B):\n"
            "   - ALLOWED: brief pedagogical framing, 'we'/'you' phrasing, rhetorical questions, and faithful Vietnamese-to-English translation.\n"
            "   - FORBIDDEN: adding numbers/versions/percentages, new libraries/APIs/commands, unsupported factual claims, or cross-lesson references ('previous lesson', 'next video').\n"
            "6. IN-VIDEO PREDICTION CHECKPOINT (`checkpoint` - ungraded):\n"
            "   - Pick **1 to 2 mid-lesson scenes** (prefer `role='predict'`; avoid first/last scene when >= 3 scenes) to attach a `checkpoint`.\n"
            "   - Set `\"checkpoint\": null` on all other scenes.\n"
            "   - Schema: `{\"question\":\"...\",\"options\":[\"...\",\"...\",\"...\"],\"correct_index\":0,\"explanation\":\"...\"}` (3–4 distinct English options, 1–2 sentence grounded explanation).\n\n"
            "Return STRICT JSON:\n"
            '{"scenes":[{"role":"hook","title":"...","slide_page":1,"bullets":["..."],"narration":"...","manim_template":null,"checkpoint":null}]}'
        )
        return Prompt(
            name="micro_video_script_generation",
            system=json_system(
                "You are an English-speaking university lecturer creating a concise, strictly grounded micro-video script in 100% natural English from slide pages."
            ),
            user=user,
        )

    neighbor_block = (
        "\n".join(f"- {t}" for t in neighbor_topics)
        if neighbor_topics
        else "(không có)"
    )
    sparse_note = (
        "\nLưu ý: Dải trang này có nhiều slide ít chữ/hình ảnh; hãy giữ số cảnh gọn, bám sát đúng chữ có trên slide, "
        "tuyệt đối KHÔNG độn thêm cảnh lặp ý hay bịa kiến thức mới.\n"
        if low_text
        else ""
    )
    lo_block = f"LO mục tiêu: {lo_line_text}\n" if lo_line_text else ""
    summary_block = f"Tóm tắt nội dung: {topic_summary}\n" if topic_summary else ""
    instructor_block = (
        f"YÊU CẦU BỔ SUNG CỦA GIẢNG VIÊN (ưu tiên đáp ứng trong phạm vi slide nguồn): {instructor_prompt.strip()}\n"
        if instructor_prompt and instructor_prompt.strip()
        else ""
    )

    user = (
        f"Học phần: {course_title}\n"
        f"Chủ đề video: {topic_title}\n"
        f"{summary_block}{lo_block}{instructor_block}"
        f"Dải trang slide nguồn: trang {page_from} đến trang {page_to}\n"
        f"Các nội dung khác cùng bộ slide (KHÔNG được nhắc 'bài trước'/'phần sau' sang các mục này):\n{neighbor_block}\n"
        f"{sparse_note}\n"
        "NỘI DUNG CÁC TRANG SLIDE NGUỒN:\n"
        f"{_format_slide_pages(pages)}\n\n"
        "YÊU CẦU KỊCH BẢN (thời lượng mục tiêu 1,5–4 phút):\n"
        f"1. Tạo từ **{min_scenes} đến {max_scenes} cảnh** (`scenes`), co gọn tự nhiên theo đúng lượng kiến thức "
        "có trên slide (KHÔNG cố kéo dài nếu ít ý và KHÔNG lặp lại nội dung cảnh trước).\n"
        "2. CẤU TRÚC MẠCH DẪN CÂU HỎI SƯ PHẠM & VAI TRÒ CẢNH (`role`):\n"
        "   - Gắn cho mỗi cảnh một `role` hợp lệ trong (`hook`, `predict`, `reveal`, `explain`, `recap`):\n"
        "     * `hook` (cảnh đầu): Đặt tình huống thực tế hoặc câu hỏi gợi tò mò dẫn dắt vấn đề bài học (bỏ qua thông tin hành chính ở trang bìa).\n"
        "     * `predict` (cảnh giữa cần suy đoán): Dẫn dắt người học tự dự đoán trước đáp án/bước tiếp theo và gắn `checkpoint` tương ứng.\n"
        "     * `reveal` (cảnh minh họa quá trình/dòng dữ liệu): Cho thấy bước biến đổi cốt lõi (chọn `manim_template` nếu khớp danh sách mẫu bên dưới).\n"
        "     * `explain`: Giải thích ngắn gọn vì sao kết quả đúng/công thức hoạt động.\n"
        "     * `recap` (cảnh cuối): Đúc kết 1 thông điệp/công thức cốt lõi và kết nối tự nhiên sang phần kiểm tra hiểu bài.\n"
        "3. Mỗi cảnh gồm:\n"
        f"   - `slide_page`: số nguyên trang slide mà cảnh giảng (BẮT BUỘC trong [{page_from}, {page_to}]).\n"
        "   - `role`: một trong `hook`, `predict`, `reveal`, `explain`, `recap`.\n"
        "   - `title`: tiêu đề ngắn cho màn hình cảnh (<= 80 ký tự).\n"
        "   - `bullets`: từ 1 đến 4 từ khóa/gạch đầu dòng thật súc tích hiển thị trên slide (<= 10 từ mỗi dòng, KHÔNG nhét đoạn văn lên slide; phần diễn giải chi tiết để `narration` đảm nhiệm; giữ thuật ngữ chuyên ngành).\n"
        f"   - `narration`: lời giảng xưng 'mình' và 'bạn' gần gũi, câu ngắn rõ ràng, có thể chèn câu hỏi tu từ, độ dài **BẮT BUỘC {min_words} đến {max_words} từ mỗi cảnh**, "
        "không chứa Markdown (`**`, `` ` ``, `#`), không emoji, không URL.\n"
        "   - `manim_template`: CHỈ điền tên mẫu nếu cảnh minh họa đúng thuật toán/dòng dữ liệu trong danh sách mẫu sau; các cảnh lý thuyết/khái niệm đặt `null` để giữ slide gốc:\n"
        f"{format_template_catalog_for_prompt()}\n"
        "4. QUY TẮC NGÔN NGỮ:\n"
        "   - Giảng hoàn toàn bằng tiếng Việt tự nhiên theo văn phong trò chuyện (xưng 'mình' – 'bạn').\n"
        "   - **BẮT BUỘC viết tiếng Việt có dấu đầy đủ (chuẩn UTF-8)** cho toàn bộ `title`, `bullets`, `narration` và `checkpoint` (TUYỆT ĐỐI KHÔNG xuất tiếng Việt không dấu; nếu văn bản nguồn trích từ PDF/OCR bị rớt dấu hoặc lỗi bảng mã thì tự khôi phục đúng dấu chính tả tiếng Việt theo ngữ cảnh bài học).\n"
        "   - Giữ nguyên tên riêng và thuật ngữ kỹ thuật phổ biến (ví dụ: Spark, RDD, SparkContext, JVM, HDFS, API, SQL).\n"
        "   - Dịch sang tiếng Việt các từ tiếng Anh thông thường (ví dụ: abstraction → lớp trừu tượng, collection → tập hợp).\n"
        "5. QUY TẮC BÁM NGUỒN (CHÍNH SÁCH B):\n"
        "   - ĐƯỢC PHÉP diễn giải sư phạm ngắn gọn, xưng 'mình'/'bạn', đặt câu hỏi dẫn dắt và câu chuyển ý mượt.\n"
        "   - CẤM TUYỆT ĐỐI tự thêm: (a) số liệu, mốc thời gian, phần trăm, phiên bản; "
        "(b) tên riêng, thư viện, API, lệnh mới không có trong slide; "
        "(c) khẳng định sự thật/kiến thức mới ngoài slide; "
        "(d) cụm từ tham chiếu ngoài bài như 'trong bài trước', 'ở phần sau', 'video tiếp theo'.\n"
        "6. ĐIỂM DỪNG DỰ ĐOÁN GIỮA VIDEO (`checkpoint` - không tính điểm):\n"
        "   - Chọn **1 đến 2 cảnh ở giữa bài** (ưu tiên cảnh có `role` là `predict`; KHÔNG đặt ở cảnh đầu tiên mở bài hoặc cảnh tổng kết cuối bài khi có từ 3 cảnh trở lên) "
        "để gắn trường `checkpoint` nhằm giúp người học tự dự đoán trước khi xem tiếp.\n"
        "   - Các cảnh khác đặt `\"checkpoint\": null`.\n"
        "   - Cấu trúc `checkpoint`: `{\"question\":\"...\",\"options\":[\"...\",\"...\",\"...\"],\"correct_index\":0,\"explanation\":\"...\"}` "
        "(3–4 phương án ngắn gọn rõ nghĩa, `correct_index` là chỉ số 0-based đúng nhất, `explanation` 1–2 câu giải thích bám sát slide, không thêm kiến thức/số liệu ngoài slide).\n\n"
        "Trả về ĐÚNG JSON:\n"
        '{"scenes":[{"role":"hook","title":"...","slide_page":1,"bullets":["..."],"narration":"...","manim_template":null,"checkpoint":null}]}'
    )
    return Prompt(
        name="micro_video_script_generation",
        system=json_system(
            "You are a Vietnamese university lecturer creating a concise, strictly grounded micro-video script from slide pages."
        ),
        user=user,
    )


def video_script_verification(
    *,
    page_from: int,
    page_to: int,
    pages: Sequence[dict[str, Any]],
    scenes: Sequence[Any],
    language: str = "vi",
) -> Prompt:
    is_en = str(language or "vi").strip().lower().startswith("en")
    rendered_scenes: list[str] = []
    for idx, scene in enumerate(scenes):
        cp_obj = getattr(scene, "checkpoint", None)
        cp_line = (
            f"\nCheckpoint: {json.dumps(cp_obj.model_dump(), ensure_ascii=False)}"
            if cp_obj is not None
            else ""
        )
        rendered_scenes.append(
            f"[Cảnh index={idx}] slide_page={scene.slide_page}\n"
            f"Title: {scene.title}\n"
            f"Bullets: {json.dumps(list(scene.bullets), ensure_ascii=False)}\n"
            f"Narration: {scene.narration}"
            f"{cp_line}"
        )
    scenes_block = "\n\n".join(rendered_scenes)

    if is_en:
        user = (
            f"Valid source page range: pages {page_from}..{page_to}.\n\n"
            "SOURCE SLIDE CONTENT:\n"
            f"{_format_slide_pages(pages)}\n\n"
            "SCENES TO VERIFY:\n"
            f"{scenes_block}\n\n"
            "VERIFICATION CRITERIA:\n"
            "- ALLOWED: introductory questions, brief pedagogical framing, restoring missing OCR diacritics, and faithful translation from Vietnamese source slides into English without adding new facts.\n"
            "- Mark `contradicted` or `not_enough_evidence` (with a concise English `reason`) ONLY if a scene:\n"
            "  1. Adds numbers, percentages, versions, or dates absent from the slides.\n"
            "  2. Introduces new proper nouns, APIs, libraries, or technical concepts absent from the slides.\n"
            "  3. Makes factual claims or concrete examples unsupported by the slides.\n"
            "  4. Uses an invalid `slide_page` or references 'previous lesson'/'next video'/'previous chapter'.\n"
            "- Do NOT reject solely due to word count if the content is faithfully grounded.\n\n"
            "Return STRICT JSON evaluating EVERY scene index:\n"
            '{"verdicts":[{"scene_index":0,"verdict":"supported|contradicted|not_enough_evidence","reason":"..."}]}'
        )
        return Prompt(
            name="micro_video_script_verification",
            system=json_system(
                "You are a strict fact-checking verifier checking English lecture video scenes against source slides (Vietnamese-to-English faithful translation is allowed)."
            ),
            user=user,
        )

    user = (
        f"Dải trang nguồn hợp lệ: trang {page_from}..{page_to}.\n\n"
        "NỘI DUNG SLIDE NGUỒN:\n"
        f"{_format_slide_pages(pages)}\n\n"
        "CÁC CẢNH CẦN KIỂM CHỨNG:\n"
        f"{scenes_block}\n\n"
        "TIÊU CHÍ CHẤM ĐỘ BÁM NGUỒN TỪNG CẢNH:\n"
        "- Được phép: câu hỏi dẫn nhập, diễn giải sư phạm ngắn gọn, khôi phục dấu tiếng Việt UTF-8 bị mất do OCR/PDF lỗi font, và dịch thuật từ tiếng Anh thông thường sang tiếng Việt nếu KHÔNG thêm kiến thức mới.\n"
        "- CHỈ đánh `contradicted` hoặc `not_enough_evidence` (kèm `reason` tiếng Việt cụ thể) nếu cảnh vi phạm tính xác thực nguồn:\n"
        "  1. Thêm số liệu, tỷ lệ, hiệu năng, phiên bản hoặc ngày tháng không có trong slide.\n"
        "  2. Thêm tên riêng, API, công cụ hoặc khái niệm kỹ thuật mới không có trong slide.\n"
        "  3. Đưa ra khẳng định kiến thức hoặc ví dụ thực tế cụ thể không được slide hậu thuẫn.\n"
        "  4. Gắn sai `slide_page` hoặc nhắc 'bài trước'/'bài sau'/'chương trước'.\n"
        "- Lưu ý: KHÔNG đánh rớt chỉ vì số từ dài hay ngắn nếu toàn bộ nội dung đều bám slide.\n\n"
        "Trả về ĐÚNG JSON cho TẤT CẢ các cảnh theo đúng index:\n"
        '{"verdicts":[{"scene_index":0,"verdict":"supported|contradicted|not_enough_evidence","reason":"..."}]}'
    )
    return Prompt(
        name="micro_video_script_verification",
        system=json_system(
            "You are a strict fact-checking verifier checking Vietnamese lecture video scenes against source slides."
        ),
        user=user,
    )


def video_script_regeneration(
    *,
    topic_title: str,
    page_from: int,
    page_to: int,
    pages: Sequence[dict[str, Any]],
    scene: Any,
    reason: str,
    min_words: int = 30,
    max_words: int = 110,
    language: str = "vi",
) -> Prompt:
    is_en = str(language or "vi").strip().lower().startswith("en")
    if is_en:
        user = (
            f"Topic: {topic_title} (pages {page_from}..{page_to})\n\n"
            "SOURCE SLIDE CONTENT:\n"
            f"{_format_slide_pages(pages)}\n\n"
            f"SCENE TO REVISE:\n{json.dumps(scene.model_dump(), ensure_ascii=False)}\n\n"
            f"REJECTION REASON:\n{reason}\n\n"
            "REVISION REQUIREMENTS:\n"
            f"- Keep `slide_page` within [{page_from}, {page_to}].\n"
            "- At most 4 concise English items in `bullets`.\n"
            f"- Write ALL fields (`title`, `bullets`, `narration`, `checkpoint`) in **100% natural English**; `narration` must be **{min_words} to {max_words} words**, no Markdown, no URL.\n"
            "- Remove any numbers/proper nouns/claims absent from the slides and avoid referencing 'previous lesson'/'next video'.\n"
            "- Preserve `role`, `manim_template`, or `checkpoint` if valid (use `null` otherwise).\n\n"
            "Return STRICT JSON for ONE scene:\n"
            '{"role":"explain","title":"...","slide_page":1,"bullets":["..."],"narration":"...","manim_template":null,"checkpoint":null}'
        )
        return Prompt(
            name="micro_video_script_regeneration",
            system=json_system(
                "You are revising a single English lecture video scene to be strictly faithful to the source slides."
            ),
            user=user,
        )
    user = (
        f"Chủ đề: {topic_title} (trang {page_from}..{page_to})\n\n"
        "NỘI DUNG SLIDE NGUỒN:\n"
        f"{_format_slide_pages(pages)}\n\n"
        f"CẢNH CẦN VIẾT LẠI:\n{json.dumps(scene.model_dump(), ensure_ascii=False)}\n\n"
        f"LÝ DO CẦN SỬA:\n{reason}\n\n"
        "YÊU CẦU VIẾT LẠI CẢNH NÀY:\n"
        f"- Giữ `slide_page` trong [{page_from}, {page_to}].\n"
        "- Tối đa 4 gạch đầu dòng trong `bullets`.\n"
        f"- `narration` tiếng Việt có dấu đầy đủ (chuẩn UTF-8) tự nhiên từ **{min_words} đến {max_words} từ**, không Markdown, không URL; đồng thời đảm bảo `title`, `bullets`, `checkpoint` cũng có dấu đầy đủ (tự khôi phục dấu nếu chữ từ OCR/PDF bị mất dấu).\n"
        "- Loại bỏ toàn bộ số liệu/tên riêng/khẳng định ngoài slide và không nhắc 'bài trước'/'bài sau'.\n"
        "- Nếu cảnh có `role`, `manim_template` hoặc `checkpoint`, giữ nguyên hoặc chỉnh lại cho bám sát slide (đặt `null` nếu không dùng).\n\n"
        "Trả về ĐÚNG JSON cho 1 cảnh:\n"
        '{"role":"explain","title":"...","slide_page":1,"bullets":["..."],"narration":"...","manim_template":null,"checkpoint":null}'
    )
    return Prompt(
        name="micro_video_script_regeneration",
        system=json_system(
            "You are revising a single lecture video scene to make it strictly faithful to the source slides."
        ),
        user=user,
    )


def micro_quiz_generation(
    *,
    course_title: str,
    topic_title: str,
    topic_summary: str | None,
    page_from: int,
    page_to: int,
    lo_code: str,
    lo_vi: str,
    lo_en: str | None = None,
    count: int = 3,
    context_parts: Sequence[str],
    question_type: str = "MCQ_SINGLE",
) -> Prompt:
    kind = _KINDS[question_type]
    lo_context = (
        f"LO tham khảo ngữ cảnh chung ({lo_code}): {lo_vi}"
        + (f" ({lo_en})" if lo_en else "")
        if lo_vi
        else ""
    )
    summary_line = f"Tóm tắt bài học: {topic_summary}\n" if topic_summary else ""
    lo_line_note = f"{lo_context}\n" if lo_context else ""

    user = (
        f"Học phần: {course_title}\n"
        f"Bài micro-content: {topic_title} (trang slide {page_from}–{page_to})\n"
        f"{summary_line}"
        f"{lo_line_note}\n"
        "QUY TẮC PHẠM VI BẮT BUỘC:\n"
        f"- Tạo ĐÚNG {count} câu hỏi ({kind.noun}) để củng cố kiến thức ĐÃ DẠY trong kịch bản video "
        f"và các trang slide {page_from}–{page_to} dưới đây.\n"
        "- TUYỆT ĐỐI KHÔNG đặt câu hỏi về khái niệm, đặc trưng hay ví dụ chưa được dạy trong kịch bản/"
        "slide nguồn bên dưới, kể cả khi khái niệm đó có xuất hiện trong phát biểu LO chung của học phần.\n"
        "- Nếu có `[Transcript video YouTube ...]`, ưu tiên bám đúng các ý thực sự được giảng trong đoạn transcript YouTube đó và không hỏi chi tiết trên slide mà đoạn video không đề cập.\n"
        "- Mỗi câu hỏi cần rõ ràng, không mơ hồ, có đúng một ý kiểm tra trọng tâm của bài.\n"
        f"{kind.rules}"
        f"{SOURCE_LANGUAGE}"
        "- **BẮT BUỘC viết tiếng Việt có dấu đầy đủ (chuẩn UTF-8)** cho toàn bộ câu hỏi, phương án và `explanation` (TUYỆT ĐỐI KHÔNG xuất tiếng Việt không dấu; tự khôi phục đúng dấu chính tả nếu văn bản từ OCR/PDF bị mất dấu).\n"
        "- QUY TẮC LỜI GIẢI THÍCH (`explanation`): Viết giải thích sư phạm bằng tiếng Việt tự nhiên cho người học. "
        "CẤM TUYỆT ĐỐI nhắc mã chunk (ví dụ: `chunk ...`, UUID), ký hiệu `[1]`, tên trường nội bộ hay tên mức Bloom "
        "(`understand`, `remember`, `apply`, `mức độ hiểu`, ...) trong `explanation`; "
        "có thể nhắc tự nhiên như 'Theo nội dung bài giảng...' hoặc 'Theo slide trang ...'.\n"
        "- Trường `lo_alignment_rationale` ghi ngắn 1 câu câu hỏi củng cố ý nào trong bài học; "
        "`source_chunk_ids` liệt kê các chunk ID trích dẫn thực tế để hệ thống lưu vết.\n\n"
        f"Nguồn nội dung bài học (kịch bản & slide trang {page_from}–{page_to}):\n"
        f"{excerpts(context_parts)}\n\n"
        'Return strict JSON:\n{"questions":[' + kind.item_json + "]}"
    )
    return Prompt(
        name="micro_quiz_generation",
        system=json_system(
            "You are a Vietnamese university assessment specialist writing concise micro-learning quiz questions strictly scoped to the provided lesson content."
        ),
        user=user,
    )


def micro_quiz_verification(
    *,
    page_from: int,
    page_to: int,
    context_parts: Sequence[str],
    questions: Sequence[Any],
    question_type: str = "MCQ_SINGLE",
) -> Prompt:
    kind = _KINDS[question_type]
    rendered = "\n\n".join(kind.render(i, q) for i, q in enumerate(questions))
    return Prompt(
        name="micro_quiz_verification",
        system=json_system("You are a strict fact-checking verifier checking micro-learning quiz scope and grounding."),
        user=(
            f"Bạn kiểm tra câu hỏi củng cố cho bài micro-content thuộc dải trang {page_from}–{page_to}.\n\n"
            f"Nguồn nội dung bài học:\n{excerpts(context_parts)}\n\n"
            "Với mỗi câu hỏi, chấm:\n"
            "- `supported`: CẢ câu hỏi, đáp án đúng VÀ phần giải thích đều được dạy rõ ràng trong nguồn trên, và đáp án nhiễu không đúng.\n"
            "- `contradicted`: sai kiến thức so với nguồn hoặc đáp án/nhiễu bị ngược.\n"
            "- `not_enough_evidence`: câu hỏi lấn sang khái niệm KHÔNG có trong kịch bản/dải trang slide hay transcript video này (ví dụ mượn ý từ LO chung chưa dạy hoặc chi tiết trên slide không có trong đoạn video YouTube) hoặc nguồn không đủ chứng minh đáp án.\n\n"
            f"{kind.check_subject}:\n{rendered}\n\n"
            "Return strict JSON evaluating EVERY question index:\n"
            f'{{"verdicts":[{kind.verdicts}]}}'
        ),
    )


def micro_quiz_regeneration(
    *,
    page_from: int,
    page_to: int,
    context_parts: Sequence[str],
    original: Any,
    reason: str,
    question_type: str = "MCQ_SINGLE",
) -> Prompt:
    kind = _KINDS[question_type]
    return Prompt(
        name="micro_quiz_regeneration",
        system=json_system("You are an assessment writer fixing one rejected micro-quiz question."),
        user=(
            f"Câu hỏi ({kind.regen_subject}) dưới đây bị loại vì chưa bám đúng nội dung bài học trang {page_from}–{page_to}. "
            f"Hãy viết lại sao cho bám sát hoàn toàn nguồn dưới đây; {kind.regen_freedom}.\n"
            "Lưu ý viết tiếng Việt có dấu đầy đủ chuẩn UTF-8 (tự khôi phục dấu nếu nguồn OCR/PDF bị mất dấu); `explanation` viết tự nhiên cho người học, TUYỆT ĐỐI không nhắc chunk ID, `[1]` hay mức Bloom.\n\n"
            f"Nguồn nội dung bài học:\n{excerpts(context_parts)}\n\n"
            f"{kind.render_rejected(original)}"
            f"Lý do bị loại: {reason}\n\n"
            "Return strict JSON for ONE corrected question:\n"
            f"{kind.item_json}"
        ),
    )
