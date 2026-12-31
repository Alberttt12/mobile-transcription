export const APP_VERSION =
  typeof __APP_VERSION__ === 'string' ? __APP_VERSION__.trim() : '1.0.0';

export const APP_COMMIT_SHA =
  typeof __APP_COMMIT_SHA__ === 'string' ? __APP_COMMIT_SHA__.trim() : 'local';

export const APP_BUILD_DATE =
  typeof __APP_BUILD_DATE__ === 'string' ? __APP_BUILD_DATE__.trim() : '';

export function formatAppVersionLabel(
  version: string = APP_VERSION,
  commitSha: string = APP_COMMIT_SHA,
  buildDate: string = APP_BUILD_DATE
): string {
  const normalizedVersion = version.trim().replace(/^v+/i, '') || '1.0.0';
  const parts: string[] = [`v${normalizedVersion}`];

  const normalizedSha = commitSha.trim();
  if (normalizedSha && normalizedSha !== 'local') {
    parts.push(normalizedSha);
  }

  const normalizedDate = buildDate.trim();
  if (normalizedDate) {
    parts.push(normalizedDate);
  }

  return parts.join(' · ');
}

export const APP_VERSION_LABEL = formatAppVersionLabel();
