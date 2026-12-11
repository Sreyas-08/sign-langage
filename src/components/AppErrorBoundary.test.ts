import test from 'node:test';
import assert from 'node:assert/strict';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { AppErrorBoundary, getInitialErrorBoundaryState } from './AppErrorBoundary';

test('AppErrorBoundary transitions to error state via getDerivedStateFromError and renders recovery UI', () => {
  const initial = getInitialErrorBoundaryState();
  assert.equal(initial.hasError, false);

  const derived = AppErrorBoundary.getDerivedStateFromError();
  assert.equal(derived.hasError, true);

  // Verify healthy child renders normally
  const healthyHtml = renderToStaticMarkup(
    React.createElement(
      AppErrorBoundary,
      null,
      React.createElement('div', null, 'SignSpeak OK'),
    ),
  );
  assert.ok(healthyHtml.includes('SignSpeak OK'));

  // Verify fallback UI includes both Reload and Clear local data actions
  const instance = new AppErrorBoundary({ children: null });
  instance.state = { ...initial, hasError: true };
  const fallbackHtml = renderToStaticMarkup(instance.render() as React.ReactElement);
  assert.ok(fallbackHtml.includes('Something went wrong'));
  assert.ok(fallbackHtml.includes('Reload SignSpeak'));
  assert.ok(fallbackHtml.includes('Clear local data'));
});
