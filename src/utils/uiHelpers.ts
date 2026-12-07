export const RETRY_NOTICE_DURATION_MS = 6000;

export const DESKTOP_NAV_LABEL = 'Desktop primary navigation';
export const MOBILE_NAV_LABEL = 'Mobile bottom navigation';

/**
 * Returns responsive Tailwind classes for the CameraStage viewport container.
 * When idle (consent / starting / error), uses aspect-auto + min-h-[320px] on
 * small screens with vertical scroll safety so nothing clips on compact phones
 * (320x568, 390x844, landscape), while preserving aspect-[4/3] from sm: upward.
 */
export function getCameraViewportClassName(isLive: boolean): string {
  if (isLive) {
    return 'relative w-full aspect-[4/3] bg-ss-camera overflow-hidden flex items-center justify-center';
  }
  return 'relative w-full aspect-auto min-h-[320px] sm:aspect-[4/3] [@media(max-height:500px)]:aspect-auto [@media(max-height:500px)]:min-h-[240px] bg-ss-camera overflow-y-auto flex flex-col';
}

export interface NavA11yConfig {
  ariaLabel: string;
  visibilityClass: string;
}

export function getNavigationA11yConfig(variant: 'desktop' | 'mobile'): NavA11yConfig {
  if (variant === 'desktop') {
    return {
      ariaLabel: DESKTOP_NAV_LABEL,
      visibilityClass: 'hidden md:flex',
    };
  }
  return {
    ariaLabel: MOBILE_NAV_LABEL,
    visibilityClass: 'block md:hidden',
  };
}

export function getNavItemAriaCurrent(activeTab: string, itemId: string): 'page' | undefined {
  return activeTab === itemId ? 'page' : undefined;
}
