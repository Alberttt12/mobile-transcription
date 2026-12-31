import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { SettingsModal } from '../components/SettingsModal';
import { APP_VERSION_LABEL, formatAppVersionLabel } from '../config/appVersion';
import type { AppSettings } from '../types/recording';

const BASE_SETTINGS: AppSettings = {
  apiKey: '',
  inputLanguage: 'en-US',
  targetLanguage: '繁體中文',
  customVocabulary: '',
  transcriptionMode: 'live',
  vadEnabled: true,
  apiRateTier: 'auto',
};

describe('App build version metadata', () => {
  it('formats version label with commit SHA and build date, omitting local placeholder and duplicate v prefix', () => {
    expect(formatAppVersionLabel('1.0.0', 'abc1234', '2026-12-31')).toBe(
      'v1.0.0 · abc1234 · 2026-12-31'
    );
    expect(formatAppVersionLabel('v1.2.3', 'local', '2026-12-31')).toBe(
      'v1.2.3 · 2026-12-31'
    );
    expect(formatAppVersionLabel('vv2.0.0', '', '')).toBe('v2.0.0');
  });

  it('resolves APP_VERSION_LABEL to a non-empty v1.0.0 label at runtime', () => {
    expect(APP_VERSION_LABEL).toMatch(/^v1\.0\.0\b/);
  });

  it('renders subtle version footer inside SettingsModal', () => {
    const html = renderToStaticMarkup(
      React.createElement(SettingsModal, {
        isOpen: true,
        settings: BASE_SETTINGS,
        onSave: () => {},
        onClose: () => {},
      })
    );

    expect(html).toContain('id="settings-app-version"');
    expect(html).toContain('class="settings-version-footer"');
    expect(html).toContain(`FlashNote ${APP_VERSION_LABEL}`);
  });
});
