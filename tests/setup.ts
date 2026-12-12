// React 19 requires this flag for async act() in hook regression tests.
Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
