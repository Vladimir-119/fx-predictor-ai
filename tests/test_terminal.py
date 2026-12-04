"""Страница терминала и доступность его статических файлов."""


async def test_terminal_serves_page_and_assets(client):
    page = await client.get("/terminal")
    assert page.status_code == 200
    for pair in ("USD/EUR", "USD/JPY", "USD/GBP", "USD/CNY"):
        assert pair in page.text
    assert (await client.get("/terminal/assets/terminal.js")).status_code == 200
