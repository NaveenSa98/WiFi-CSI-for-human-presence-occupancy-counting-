// Shared dashboard state. Components subscribe and re-render when it changes; nothing else holds state.

/**
 * @param {object} initial  starting state
 * @returns {{get: () => object, set: (patch: object) => void, subscribe: (fn: (state: object) => void) => () => void}}
 */
export function createStore(initial) {
  let state = { ...initial };
  const listeners = new Set();
  return {
    get: () => state,
    set(patch) {
      state = { ...state, ...patch };
      listeners.forEach((fn) => fn(state));
    },
    subscribe(fn) {
      listeners.add(fn);
      fn(state);
      return () => listeners.delete(fn);
    },
  };
}
