# Публикация на PyPI (для мейнтейнера)

Публикация идёт через **Trusted Publishing**: GitHub Actions получает короткоживущий OIDC-токен прямо от PyPI.
API-токены не создаются и нигде не хранятся. Workflow: [`.github/workflows/release.yml`](../.github/workflows/release.yml).

## Один раз

1. Зарегистрируйтесь на <https://pypi.org/account/register/>, подтвердите email и включите 2FA
   (Account settings → Two factor authentication). Без 2FA PyPI не даст публиковать.
2. Откройте <https://pypi.org/manage/account/publishing/> → **Add a new pending publisher** → вкладка GitHub:
   - PyPI Project Name: `lostwave`
   - Owner: `pul1otbabuli`
   - Repository name: `lostwave`
   - Workflow name: `release.yml`
   - Environment name: `pypi`

   «Pending» означает, что проекта на PyPI ещё нет: он появится при первой публикации, и имя закрепится за вами.
3. В GitHub: репозиторий → Settings → Environments → **New environment** `pypi`. Можно добавить
   *Required reviewers* (себя): тогда каждый релиз ждёт вашего нажатия «Approve».

## Каждый релиз

1. Поднимите версию в `pyproject.toml` и `lostwave/__init__.py`, допишите `CHANGELOG.md`, закоммитьте.
2. Поставьте тег и запушьте его (тег должен совпадать с версией, workflow это проверяет):
   ```bash
   git tag v0.3.0
   git push origin v0.3.0
   ```
3. Actions → *Release*: соберётся sdist и wheel, затем загрузится на PyPI. Через минуту работает
   `pip install lostwave`.
4. (Необязательно) Создайте GitHub Release на этот тег с текстом из CHANGELOG и приложите демо-WAV.

## Проверить сборку локально

```bash
pip install build
python -m build                    # dist/lostwave-0.3.0.tar.gz и .whl
python -m venv /tmp/clean && /tmp/clean/bin/pip install dist/*.whl
/tmp/clean/bin/lostwave song dark_ambient --seed 1 -o /tmp/song
```

Если хочется сначала прогнать на тестовом индексе, заведите такой же pending publisher на <https://test.pypi.org>
и временно добавьте в шаг публикации `with: repository-url: https://test.pypi.org/legacy/`.
