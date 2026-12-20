import streamlit as st

from ingest import crops_on_page, describe_crop, extract_images, extract_pages
from retrieve import DEFAULT_COLLECTION, index_pages, search

PREVIEW_CHARS = 2000


def main():
    st.set_page_config(page_title="TechManualRAG", layout="wide")
    st.title("TechManualRAG: Инженерный Поиск")
    st.markdown("Система мультимодальной обработки технических руководств.")

    uploaded_file = st.file_uploader("Загрузить PDF руководство", type=["pdf"])

    if uploaded_file is not None:
        raw = uploaded_file.getvalue()
        try:
            pages = extract_pages(raw)
        except ValueError as exc:
            st.error(f"Не удалось обработать PDF: {exc}")
        else:
            try:
                images = extract_images(raw)
            except ValueError as exc:
                images = []
                st.caption(f"Изображения не прочитаны: {exc}")
            st.success(f"Файл загружен. Извлечено страниц: {len(pages)}.")

            # Indexing is behind an explicit button, not automatic on upload:
            # embedding a large manual takes real time, and Streamlit reruns
            # this script on every widget interaction.
            st.caption(
                "При первом запуске индексации скачивается локальная модель "
                "эмбеддингов (~130 МБ). Это происходит один раз."
            )
            if st.button("Проиндексировать", type="primary"):
                with st.spinner("Индексируем руководство..."):
                    try:
                        indexed = index_pages(pages, DEFAULT_COLLECTION)
                    except ValueError as exc:
                        st.error(f"Не удалось проиндексировать: {exc}")
                    except OSError as exc:
                        # The embedded Qdrant store is a local directory held
                        # open by whichever client has it; a second process
                        # (or a stale lock) surfaces here.
                        st.error(f"Не удалось открыть хранилище Qdrant: {exc}")
                    else:
                        if indexed == 0:
                            st.warning(
                                "В документе нет извлекаемого текста, "
                                "индексировать нечего."
                            )
                        else:
                            st.success(
                                f"Проиндексировано чанков: {indexed} "
                                f"(страниц: {len(pages)})."
                            )

            for page in pages:
                with st.expander(f"Страница {page.page_no}"):
                    if page.text:
                        st.text(page.text[:PREVIEW_CHARS])
                    else:
                        st.caption("(на этой странице нет извлекаемого текста)")
                    page_crops = crops_on_page(images, page.page_no)
                    if page_crops:
                        st.caption("Изображения на странице")
                        for crop in page_crops:
                            st.text(describe_crop(crop))
                    else:
                        st.caption("Изображений на странице нет.")

    with st.sidebar:
        st.subheader("Страницы")
        page_from = st.number_input(
            "С страницы",
            min_value=1,
            value=None,
            step=1,
            placeholder="любая",
        )
        page_to = st.number_input(
            "По страницу",
            min_value=1,
            value=None,
            step=1,
            placeholder="любая",
        )
        min_score = st.slider(
            "Минимальный score",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
        )

    query = st.text_input("Введите запрос к документации:")

    if st.button("Найти") and query:
        # One filled bound is enough. Requiring both used to drop the filter
        # and search the whole manual.
        page_range = None
        if page_from is not None or page_to is not None:
            page_range = (
                int(page_from) if page_from is not None else None,
                int(page_to) if page_to is not None else None,
            )
        score_floor = min_score if min_score > 0.0 else None
        with st.spinner("Ищем в базе знаний..."):
            try:
                results = search(
                    query,
                    DEFAULT_COLLECTION,
                    pages=page_range,
                    min_score=score_floor,
                )
            except ValueError as exc:
                st.error(str(exc))
                results = []

        if not results:
            st.info(
                "Ничего не найдено. Загрузите PDF выше и нажмите «Проиндексировать»."
            )
        else:
            for result in results:
                with st.expander(
                    f"Страница {result.page_no} · score {result.score:.3f}"
                ):
                    st.write(result.text)


if __name__ == "__main__":
    main()
