"""Tests for atomic same-source field groups (`SettingsConfigDict.same_source_fields`).

When ``same_source_fields=('account', 'token')`` is configured, the named fields are
always taken together from one and the same settings input (constructor arguments,
process environment, CLI arguments, one ``.env`` file, one secrets directory or one
custom source return value). The highest-priority input that provides the whole group
with non-empty string values wins; the group is never assembled from several inputs.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import Field, SecretBytes, SecretStr, ValidationError
from pydantic.fields import FieldInfo

from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    SettingsError,
)


class _RecordingCustomSource(PydanticBaseSettingsSource):
    """Custom source that records how often it is called and what it could see."""

    def __init__(
        self,
        settings_cls: type[BaseSettings],
        return_value: dict[str, Any] | None = None,
        *,
        on_call: Any | None = None,
    ) -> None:
        super().__init__(settings_cls)
        self.return_value = return_value or {}
        self.on_call = on_call
        self.call_count = 0
        self.seen_current_state: dict[str, Any] | None = None
        self.seen_sources_data: dict[str, dict[str, Any]] | None = None

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        self.call_count += 1
        self.seen_current_state = dict(self.current_state)
        self.seen_sources_data = {name: dict(data) for name, data in self.settings_sources_data.items()}
        if self.on_call is not None:
            self.on_call(self)
        return dict(self.return_value)


def _write_env(path: Path, content: str) -> Path:
    path.write_text(content)
    return path


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------


def test_same_source_fields_omitted_keeps_per_field_merge(tmp_path: Path, env) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=dot-account\nTOKEN=dot-token\n')
    env.set('ACCOUNT', 'env-account')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file)

        account: str
        token: str

    # Without the feature the two fields are merged independently: account from env,
    # token from the dotenv file (the original rotation-mixing behaviour).
    settings = Settings()
    assert settings.account == 'env-account'
    assert settings.token == 'dot-token'


def test_same_source_fields_empty_tuple_keeps_per_field_merge(tmp_path: Path, env) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=dot-account\nTOKEN=dot-token\n')
    env.set('ACCOUNT', 'env-account')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=())

        account: str
        token: str

    settings = Settings()
    assert settings.account == 'env-account'
    assert settings.token == 'dot-token'


def test_same_source_fields_must_be_a_tuple() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=['account', 'token'])  # type: ignore[arg-type]

        account: str
        token: str

    with pytest.raises(SettingsError, match='expected a tuple'):
        Settings(account='a', token='t')


def test_same_source_fields_entries_must_be_strings() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 123))  # type: ignore[arg-type]

        account: str
        token: str

    with pytest.raises(SettingsError, match='every entry must be a field name string'):
        Settings(account='a', token='t')


@pytest.mark.parametrize(
    'bad_value',
    [
        ('account',),
        ('account', 'account'),
    ],
)
def test_same_source_fields_needs_two_distinct_names(bad_value: tuple[str, ...]) -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=bad_value)

        account: str
        token: str

    with pytest.raises(SettingsError, match='at least two distinct field names'):
        Settings(account='a', token='t')


def test_same_source_fields_unknown_field_name_raises() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'missing'))

        account: str
        token: str

    with pytest.raises(SettingsError, match="'missing' is not a top-level field"):
        Settings(account='a', token='t')


def test_same_source_fields_aliased_field_raises() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'token'))

        account: str = Field(alias='account_alias')
        token: str

    with pytest.raises(SettingsError, match="field 'account' must not define an alias"):
        Settings(account_alias='a', token='t')


def test_same_source_fields_validation_alias_only_raises() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'token'))

        account: str = Field(validation_alias='account_alias')
        token: str

    with pytest.raises(SettingsError, match="field 'account' must not define an alias"):
        Settings(account_alias='a', token='t')


def test_same_source_fields_field_with_default_raises() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'token'))

        account: str = 'default-account'
        token: str

    with pytest.raises(SettingsError, match="field 'account' must not have a default value"):
        Settings(token='t')


def test_same_source_fields_field_with_default_factory_raises() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'token'))

        account: str = Field(default_factory=lambda: 'default-account')
        token: SecretStr

    with pytest.raises(SettingsError, match="field 'account' must not have a default value"):
        Settings(token='t')


@pytest.mark.parametrize('annotation', [int, bool, SecretBytes, str | None])
def test_same_source_fields_rejects_non_string_types(annotation: Any) -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'token'))

        account: annotation  # type: ignore[valid-type]
        token: str

    with pytest.raises(SettingsError, match='must be annotated as `str` or `SecretStr`'):
        Settings(account='a', token='t')


def test_same_source_fields_accepts_str_secretstr_and_constrained_fields() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'token'))

        account: str = Field(min_length=2)
        token: SecretStr

    settings = Settings(account='ac', token='tok')
    assert settings.account == 'ac'
    assert settings.token.get_secret_value() == 'tok'


def test_same_source_fields_config_is_validated_on_every_construction() -> None:
    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'token'))

        account: str
        token: str

    # The class is created fine; every construction re-validates the (valid) config.
    assert Settings(account='a', token='t').account == 'a'
    assert Settings(account='b', token='t').account == 'b'


def test_same_source_fields_can_be_set_as_class_kwarg() -> None:
    class Settings(BaseSettings, same_source_fields=('account', 'token')):  # type: ignore[call-arg]
        account: str
        token: SecretStr

    assert Settings.model_config['same_source_fields'] == ('account', 'token')
    settings = Settings(account='kwarg-a', token='kwarg-t')
    assert settings.account == 'kwarg-a'
    assert settings.token.get_secret_value() == 'kwarg-t'


def test_same_source_fields_with_populate_by_name_still_uses_field_names(tmp_path: Path) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=env-account\nTOKEN=env-token\n')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            env_file=env_file,
            populate_by_name=True,
            same_source_fields=('account', 'token'),
        )

        account: str
        token: SecretStr

    settings = Settings()
    assert settings.account == 'env-account'
    assert settings.token.get_secret_value() == 'env-token'


# ---------------------------------------------------------------------------
# Multiple .env files: each file is one independent input
# ---------------------------------------------------------------------------


def test_group_from_later_env_file_wins_atomically(tmp_path: Path) -> None:
    old_env = _write_env(tmp_path / '.env', 'ACCOUNT=old-account\nTOKEN=old-token\nREGION=old\n')
    new_env = _write_env(
        tmp_path / '.env.rotated',
        'ACCOUNT="new-account"\nTOKEN=\'new-token\'\nREGION=new\n',
    )

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            env_file=(old_env, new_env),
            same_source_fields=('account', 'token'),
        )

        account: str
        token: SecretStr
        region: str

    settings = Settings()
    # The later file provides the complete rotated pair and wins the whole group,
    # quotes are stripped by the usual dotenv parsing.
    assert settings.account == 'new-account'
    assert settings.token.get_secret_value() == 'new-token'
    # Fields outside the group keep the usual per-field (last-file-wins) merge.
    assert settings.region == 'new'


def test_group_skips_incomplete_higher_env_file(tmp_path: Path) -> None:
    old_env = _write_env(tmp_path / '.env', 'ACCOUNT=old-account\nTOKEN=old-token\n')
    partial_env = _write_env(tmp_path / '.env.partial', 'ACCOUNT=new-account\n')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            env_file=(old_env, partial_env),
            same_source_fields=('account', 'token'),
        )

        account: str
        token: SecretStr

    # The higher-priority file only sets account, so it is not a usable group input;
    # the complete lower-priority file supplies the whole pair.
    settings = Settings()
    assert settings.account == 'old-account'
    assert settings.token.get_secret_value() == 'old-token'


def test_group_skips_env_file_with_empty_group_value(tmp_path: Path) -> None:
    old_env = _write_env(tmp_path / '.env', 'ACCOUNT=old-account\nTOKEN=old-token\n')
    empty_token_env = _write_env(
        tmp_path / '.env.empty',
        'ACCOUNT=new-account\nTOKEN=\n',
    )

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            env_file=(old_env, empty_token_env),
            same_source_fields=('account', 'token'),
        )

        account: str
        token: str

    settings = Settings()
    assert settings.account == 'old-account'
    assert settings.token == 'old-token'


def test_group_three_env_files_priority_is_config_order(tmp_path: Path) -> None:
    files = [
        _write_env(tmp_path / f'.env.{gen}', f'ACCOUNT=account-{gen}\nTOKEN=token-{gen}\n')
        for gen in ('g1', 'g2', 'g3')
    ]

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'token'))

        account: str
        token: str

    settings = Settings(_env_file=tuple(files))
    assert (settings.account, settings.token) == ('account-g3', 'token-g3')

    settings = Settings(_env_file=tuple(reversed(files)))
    assert (settings.account, settings.token) == ('account-g1', 'token-g1')


def test_group_no_usable_env_file_raises_settings_error(tmp_path: Path) -> None:
    _write_env(tmp_path / '.env', 'ACCOUNT=only-account\nOTHER=value\n')
    _write_env(tmp_path / '.env.2', 'TOKEN=only-token\n')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            env_file=(tmp_path / '.env', tmp_path / '.env.2'),
            same_source_fields=('account', 'token'),
        )

        account: str
        token: str

    with pytest.raises(SettingsError, match='could not be resolved'):
        Settings()


def test_group_dotenv_quotes_follow_original_rules_and_references_stay_literal(tmp_path: Path, env) -> None:
    # Even if the referenced variable exists in the process environment, the group
    # reader keeps the reference text literally instead of expanding it.
    env.set('GROUP_REF', 'expanded-from-env')
    env_file = _write_env(
        tmp_path / '.env',
        'ACCOUNT="rot-account"\nTOKEN=${GROUP_REF}\nSINGLE=\'$GROUP_REF\'\n',
    )

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: str
        single: str

    settings = Settings()
    assert settings.account == 'rot-account'
    assert settings.token == '${GROUP_REF}'
    # Non-group fields still go through the regular dotenv source (interpolation and
    # quote rules unchanged for them).
    assert settings.single == '$GROUP_REF'


def test_group_dotenv_respects_prefix_and_case_insensitive_names(tmp_path: Path) -> None:
    env_file = _write_env(
        tmp_path / '.env',
        'SVC_ACCOUNT=prefix-account\nSVC_TOKEN=prefix-token\n\n',
    )

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            env_file=env_file,
            env_prefix='svc_',
            same_source_fields=('account', 'token'),
        )

        account: str
        token: SecretStr

    settings = Settings()
    assert settings.account == 'prefix-account'
    assert settings.token.get_secret_value() == 'prefix-token'


def test_group_missing_env_file_path_is_skipped(tmp_path: Path) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=dot-account\nTOKEN=dot-token\n')
    missing_file = tmp_path / 'does-not-exist.env'

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            env_file=(missing_file, env_file),
            same_source_fields=('account', 'token'),
        )

        account: str
        token: SecretStr

    # The missing path contributes no input; the existing complete file wins.
    settings = Settings()
    assert settings.account == 'dot-account'
    assert settings.token.get_secret_value() == 'dot-token'


def test_group_uses_repo_tmp_files_fixture_for_multiple_env_files(tmp_files) -> None:
    tmp_files.write(
        {
            '.env': 'ACCOUNT=fixture-old\nTOKEN=fixture-old-token\n',
            '.env.rotation': 'ACCOUNT=fixture-new\nTOKEN=fixture-new-token\n',
        }
    )

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            env_file=(tmp_files.basedir / '.env', tmp_files.basedir / '.env.rotation'),
            same_source_fields=('account', 'token'),
        )

        account: str
        token: SecretStr

    settings = Settings()
    assert settings.account == 'fixture-new'
    assert settings.token.get_secret_value() == 'fixture-new-token'


# ---------------------------------------------------------------------------
# Multiple secrets directories: each directory is one independent input
# ---------------------------------------------------------------------------


def _make_generation_dir(root: Path, name: str, account: str, token: str) -> Path:
    generation = root / 'generations' / name
    generation.mkdir(parents=True, exist_ok=True)
    (generation / 'account').write_text(f'{account}\n')
    (generation / 'token').write_text(f'{token}\n')
    return generation


def test_group_from_multiple_secrets_dirs_priority_and_fallback(tmp_path: Path) -> None:
    dir1 = tmp_path / 'secrets-old'
    dir2 = tmp_path / 'secrets-new'
    dir1.mkdir()
    dir2.mkdir()
    (dir1 / 'account').write_text('dir1-account\n')
    (dir1 / 'token').write_text('dir1-token\n')
    (dir1 / 'note').write_text('note-from-dir1\n')
    # dir2 is configured last (higher priority) but only carries the account file,
    # so it is not a usable group input.
    (dir2 / 'account').write_text('dir2-account\n')
    (dir2 / 'note').write_text('note-from-dir2\n')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'token'))

        account: str
        token: SecretStr
        note: str

    settings = Settings(_secrets_dir=(dir1, dir2))
    assert settings.account == 'dir1-account'
    assert settings.token.get_secret_value() == 'dir1-token'
    # The group exclusion does not affect other fields: `note` keeps last-dir-wins.
    assert settings.note == 'note-from-dir2'

    settings = Settings(_secrets_dir=(dir2, dir1))
    assert settings.account == 'dir1-account'
    assert settings.token.get_secret_value() == 'dir1-token'
    assert settings.note == 'note-from-dir1'


def test_group_no_usable_secrets_dir_raises_settings_error(tmp_path: Path) -> None:
    dir1 = tmp_path / 'dir1'
    dir2 = tmp_path / 'dir2'
    dir1.mkdir()
    dir2.mkdir()
    (dir1 / 'account').write_text('only-account\n')
    (dir2 / 'token').write_text('only-token\n')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(
            secrets_dir=(dir1, dir2),
            same_source_fields=('account', 'token'),
        )

        account: str
        token: SecretStr

    with pytest.raises(SettingsError, match='could not be resolved'):
        Settings()


def test_group_secrets_symlink_atomic_rotation_between_constructions(tmp_path: Path) -> None:
    gen1 = _make_generation_dir(tmp_path, 'gen1', 'gen1-account', 'gen1-token')
    gen2 = _make_generation_dir(tmp_path, 'gen2', 'gen2-account', 'gen2-token')
    current = tmp_path / 'secrets-current'
    current.symlink_to(gen1, target_is_directory=True)

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(secrets_dir=current, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

    first = Settings()
    assert first.account == 'gen1-account'
    assert first.token.get_secret_value() == 'gen1-token'

    # Publisher rotates the link atomically; generation directories stay untouched.
    next_link = tmp_path / 'secrets-current-next'
    next_link.symlink_to(gen2, target_is_directory=True)
    os.replace(next_link, current)

    second = Settings()
    assert second.account == 'gen2-account'
    assert second.token.get_secret_value() == 'gen2-token'


def test_group_secrets_symlink_switch_during_construction_uses_one_generation(tmp_path: Path) -> None:
    gen1 = _make_generation_dir(tmp_path, 'gen1', 'gen1-account', 'gen1-token')
    gen2 = _make_generation_dir(tmp_path, 'gen2', 'gen2-account', 'gen2-token')
    current = tmp_path / 'secrets-current'
    current.symlink_to(gen1, target_is_directory=True)
    next_link = tmp_path / 'secrets-current-next'
    next_link.symlink_to(gen2, target_is_directory=True)

    class RotateLinkSource(PydanticBaseSettingsSource):
        """Custom source placed immediately before the secrets source; it rotates the
        symlink while the construction is in progress."""

        def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
            return None, field_name, False

        def __call__(self) -> dict[str, Any]:
            os.replace(next_link, current)
            return {}

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(secrets_dir=current, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            return (
                init_settings,
                env_settings,
                dotenv_settings,
                RotateLinkSource(settings_cls),
                file_secret_settings,
            )

    settings = Settings()
    # The whole group comes from one generation (the one the link pointed at while
    # the secrets input was evaluated); gen1/gen2 files are never combined.
    assert settings.account == 'gen2-account'
    assert settings.token.get_secret_value() == 'gen2-token'
    assert os.readlink(current) == str(gen2)


# ---------------------------------------------------------------------------
# Cross-source priority: each source / input is one candidate
# ---------------------------------------------------------------------------


def test_group_env_pair_beats_dotenv_pair(tmp_path: Path, env) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=dot-account\nTOKEN=dot-token\n')
    env.set('ACCOUNT', 'env-account')
    env.set('TOKEN', 'env-token')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

    settings = Settings()
    assert settings.account == 'env-account'
    assert settings.token.get_secret_value() == 'env-token'


def test_group_partial_env_does_not_mix_with_dotenv_pair(tmp_path: Path, env) -> None:
    """The reported rotation bug: a new account in the environment alongside the old
    token in the dotenv file must not be assembled into one group."""
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=old-account\nTOKEN=old-token\n')
    env.set('ACCOUNT', 'new-account')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

    settings = Settings()
    # Environment input is incomplete (no TOKEN) -> the complete dotenv pair wins.
    assert settings.account == 'old-account'
    assert settings.token.get_secret_value() == 'old-token'


def test_group_init_pair_beats_env_and_dotenv(tmp_path: Path, env) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=dot-account\nTOKEN=dot-token\n')
    env.set('ACCOUNT', 'env-account')
    env.set('TOKEN', 'env-token')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

    settings = Settings(account='init-account', token='init-token')
    assert settings.account == 'init-account'
    assert settings.token.get_secret_value() == 'init-token'


def test_group_partial_init_falls_through_to_complete_lower_input(tmp_path: Path) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=dot-account\nTOKEN=dot-token\n')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

    # Init provides only account (non-empty string) -> its input is not usable as a
    # group; the dotenv file supplies the complete pair.
    settings = Settings(account='init-account')
    assert settings.account == 'dot-account'
    assert settings.token.get_secret_value() == 'dot-token'


def test_group_cli_pair_beats_dotenv_pair(tmp_path: Path) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=dot-account\nTOKEN=dot-token\n')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

    settings = Settings(_cli_parse_args=['--account', 'cli-account', '--token', 'cli-token'])
    assert settings.account == 'cli-account'
    assert settings.token.get_secret_value() == 'cli-token'


def test_group_partial_cli_falls_back_to_dotenv_pair(tmp_path: Path) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=dot-account\nTOKEN=dot-token\n')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

    settings = Settings(_cli_parse_args=['--account', 'cli-account'])
    assert settings.account == 'dot-account'
    assert settings.token.get_secret_value() == 'dot-token'


def test_group_custom_source_return_is_one_input_in_priority_order(tmp_path: Path) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=dot-account\nTOKEN=dot-token\n')

    class CustomPairSource(PydanticBaseSettingsSource):
        def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
            return None, field_name, False

        def __call__(self) -> dict[str, Any]:
            return {'account': 'custom-account', 'token': 'custom-token'}

    class HigherCustomSettings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            return init_settings, env_settings, CustomPairSource(settings_cls), dotenv_settings

    settings = HigherCustomSettings()
    assert settings.account == 'custom-account'
    assert settings.token.get_secret_value() == 'custom-token'

    class LowerCustomSettings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            return init_settings, env_settings, dotenv_settings, CustomPairSource(settings_cls)

    settings = LowerCustomSettings()
    assert settings.account == 'dot-account'
    assert settings.token.get_secret_value() == 'dot-token'


# ---------------------------------------------------------------------------
# Custom-source observability and one-call / locking semantics
# ---------------------------------------------------------------------------


def test_group_custom_source_sees_winning_group_in_current_state(tmp_path: Path) -> None:
    env_file = _write_env(
        tmp_path / '.env',
        'ACCOUNT=dot-account\nTOKEN=dot-token\nREGION=us\n',
    )
    holder: dict[str, _RecordingCustomSource] = {}

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr
        region: str

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            probe = _RecordingCustomSource(settings_cls, return_value={'region': 'from-custom'})
            holder['probe'] = probe
            return init_settings, env_settings, dotenv_settings, probe, file_secret_settings

    settings = Settings()
    probe = holder['probe']
    assert settings.account == 'dot-account'
    assert settings.token.get_secret_value() == 'dot-token'
    assert probe.call_count == 1
    assert probe.seen_current_state == {
        'region': 'us',
        'account': 'dot-account',
        'token': 'dot-token',
    }


def test_group_custom_source_sees_no_group_when_no_prior_usable_input() -> None:
    holder: dict[str, _RecordingCustomSource] = {}

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'token'))

        account: str
        token: str

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            probe = _RecordingCustomSource(settings_cls)
            holder['probe'] = probe
            return probe, init_settings, env_settings, dotenv_settings, file_secret_settings

    settings = Settings(account='init-a', token='init-t')
    probe = holder['probe']
    assert settings.account == 'init-a'
    # The probe runs first, before the init source that eventually supplies the group.
    assert probe.call_count == 1
    assert probe.seen_current_state == {}
    assert probe.seen_sources_data == {}


def test_group_settings_sources_data_never_contains_group_fields(tmp_path: Path) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=dot-account\nTOKEN=dot-token\nOTHER=keep\n')
    holder: dict[str, _RecordingCustomSource] = {}

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr
        other: str = 'default-other'

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            probe = _RecordingCustomSource(settings_cls)
            holder['probe'] = probe
            return init_settings, env_settings, dotenv_settings, probe, file_secret_settings

    Settings()
    probe = holder['probe']
    assert probe.seen_sources_data is not None
    for source_name, data in probe.seen_sources_data.items():
        assert 'account' not in data, source_name
        assert 'token' not in data, source_name
    # Non-group data is still shared verbatim.
    assert probe.seen_sources_data['DotEnvSettingsSource'] == {'other': 'keep'}


def test_group_selection_is_locked_before_later_custom_source_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=dot-account\nTOKEN=dot-token\n')

    def mutate_during_call(source: _RecordingCustomSource) -> None:
        # A later custom source tries to rotate the environment and the file while
        # the construction is already underway.
        monkeypatch.setenv('ACCOUNT', 'mutated-account')
        env_file.write_text('ACCOUNT=mutated-file-account\nTOKEN=mutated-file-token\n')

    holder: dict[str, _RecordingCustomSource] = {}

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            probe = _RecordingCustomSource(settings_cls, on_call=mutate_during_call)
            holder['probe'] = probe
            return init_settings, env_settings, dotenv_settings, probe, file_secret_settings

    settings = Settings()
    probe = holder['probe']
    # The group was selected from the dotenv input before the probe ran; the
    # in-construction mutations cannot replace it.
    assert probe.call_count == 1
    assert settings.account == 'dot-account'
    assert settings.token.get_secret_value() == 'dot-token'

    # A fresh construction re-reads the mutated file and picks up the new pair.
    reloaded = Settings()
    assert reloaded.account == 'mutated-file-account'
    assert reloaded.token.get_secret_value() == 'mutated-file-token'


def test_group_each_construction_rereads_sources(tmp_path: Path) -> None:
    secrets_dir = tmp_path / 'secrets'
    secrets_dir.mkdir()
    (secrets_dir / 'account').write_text('gen1-account\n')
    (secrets_dir / 'token').write_text('gen1-token\n')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(secrets_dir=secrets_dir, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

    assert Settings().account == 'gen1-account'
    (secrets_dir / 'account').write_text('gen2-account\n')
    (secrets_dir / 'token').write_text('gen2-token\n')
    reloaded = Settings()
    assert reloaded.account == 'gen2-account'
    assert reloaded.token.get_secret_value() == 'gen2-token'


# ---------------------------------------------------------------------------
# Validation of the selected values
# ---------------------------------------------------------------------------


def test_group_selected_values_failing_model_validation_raise_validation_error(tmp_path: Path) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=ab\nTOKEN=tok\n')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str = Field(min_length=3)
        token: SecretStr

    # The selected input is usable (both values are non-empty strings), but its
    # values fail model validation: the normal ValidationError is raised and the
    # implementation must not silently switch to another source.
    with pytest.raises(ValidationError) as exc_info:
        Settings()
    assert 'account' in str(exc_info.value)


def test_group_secret_str_values_validate_and_mask(tmp_path: Path) -> None:
    env_file = _write_env(tmp_path / '.env', 'ACCOUNT=service-account\nTOKEN=super-secret\n')

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(env_file=env_file, same_source_fields=('account', 'token'))

        account: str
        token: SecretStr

    settings = Settings()
    assert settings.account == 'service-account'
    assert isinstance(settings.token, SecretStr)
    assert settings.token.get_secret_value() == 'super-secret'
    assert settings.model_dump() == {'account': 'service-account', 'token': SecretStr('super-secret')}
    assert 'super-secret' not in settings.model_dump_json()


# ---------------------------------------------------------------------------
# Plain function sources are also single inputs
# ---------------------------------------------------------------------------


def test_group_plain_function_source_counts_as_one_input() -> None:
    def custom_function_source() -> dict[str, str]:
        return {'account': 'fn-account', 'token': 'fn-token'}

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'token'))

        account: str
        token: str

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[Any, ...]:
            return init_settings, custom_function_source

    settings = Settings()
    assert settings.account == 'fn-account'
    assert settings.token == 'fn-token'


def test_group_with_plain_function_source_absent_group_still_raises() -> None:
    def custom_function_source() -> dict[str, str]:
        return {'unrelated': 'value'}

    class Settings(BaseSettings):
        model_config = SettingsConfigDict(same_source_fields=('account', 'token'))

        account: str
        token: str

        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[Any, ...]:
            return (custom_function_source,)

    with pytest.raises(SettingsError, match='could not be resolved'):
        Settings()
