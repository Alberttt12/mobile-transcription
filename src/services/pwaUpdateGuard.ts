export class PwaUpdateGuard {
  private autoReloadBlocked = false;
  private updateAvailable = false;
  private reloading = false;
  private readonly listeners = new Set<() => void>();
  private readonly reloadFn: () => void;

  constructor(reloadFn: () => void = () => window.location.reload()) {
    this.reloadFn = reloadFn;
  }

  setAutoReloadBlocked(blocked: boolean): void {
    this.autoReloadBlocked = blocked;
  }

  isUpdateAvailable(): boolean {
    return this.updateAvailable;
  }

  private notifyListeners(): void {
    for (const listener of this.listeners) {
      listener();
    }
  }

  handleControllerChange(hadController: boolean): boolean {
    if (!hadController || this.reloading) {
      return false;
    }
    if (this.autoReloadBlocked) {
      this.updateAvailable = true;
      this.notifyListeners();
      return false;
    }
    this.reloading = true;
    this.reloadFn();
    return true;
  }

  applyPendingUpdate(): boolean {
    if (this.reloading) {
      return false;
    }
    this.reloading = true;
    this.updateAvailable = false;
    this.notifyListeners();
    this.reloadFn();
    return true;
  }

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  resetForTests(): void {
    this.autoReloadBlocked = false;
    this.updateAvailable = false;
    this.reloading = false;
    this.listeners.clear();
  }
}

export const pwaUpdateGuard = new PwaUpdateGuard();

let listenerInitialized = false;

export function initPwaUpdateListener(): void {
  if (listenerInitialized) return;
  if (typeof navigator === 'undefined' || !('serviceWorker' in navigator)) {
    return;
  }
  listenerInitialized = true;
  const hadController = Boolean(navigator.serviceWorker.controller);
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    pwaUpdateGuard.handleControllerChange(hadController);
  });
}
