import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { ImageLightbox } from './ImageLightbox';

describe('ImageLightbox', () => {
  it('exposes a labelled modal dialog and initially focuses its close button', () => {
    render(<ImageLightbox src="/preview.png" title="前时相" onClose={vi.fn()} />);

    const dialog = screen.getByRole('dialog', { name: '前时相' });
    const close = screen.getByRole('button', { name: '关闭前时相预览' });
    expect(dialog.getAttribute('aria-modal')).toBe('true');
    expect(document.activeElement).toBe(close);
  });

  it('requests closure for Escape and keeps Tab focus inside the dialog', () => {
    const onClose = vi.fn();
    render(<ImageLightbox src="/preview.png" title="输入影像" onClose={onClose} />);

    const close = screen.getByRole('button', { name: '关闭输入影像预览' });
    fireEvent.keyDown(document, { key: 'Tab' });
    expect(document.activeElement).toBe(close);
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('requests closure only when the backdrop itself is clicked', () => {
    const onClose = vi.fn();
    render(<ImageLightbox src="/preview.png" title="输入影像" onClose={onClose} />);

    const dialog = screen.getByRole('dialog', { name: '输入影像' });
    fireEvent.click(screen.getByRole('img', { name: '输入影像' }));
    expect(onClose).not.toHaveBeenCalled();
    fireEvent.click(dialog);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it('restores focus to the trigger when it closes or unmounts', () => {
    const trigger = document.createElement('button');
    document.body.append(trigger);
    trigger.focus();

    const { unmount } = render(<ImageLightbox src="/preview.png" title="输入影像" onClose={vi.fn()} />);
    unmount();
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });

  it('reports image failures and clears the error when src or title changes', () => {
    const { rerender } = render(<ImageLightbox src="/bad.png" title="输入影像" onClose={vi.fn()} />);
    fireEvent.error(screen.getByRole('img', { name: '输入影像' }));
    expect(screen.getByRole('alert').textContent).toContain('输入影像加载失败');

    rerender(<ImageLightbox src="/good.png" title="语义分割结果" onClose={vi.fn()} />);
    expect(screen.queryByRole('alert')).toBeNull();
    expect(screen.getByRole('img', { name: '语义分割结果' }).getAttribute('src')).toBe('/good.png');

    fireEvent.error(screen.getByRole('img', { name: '语义分割结果' }));
    rerender(<ImageLightbox src="/good.png" title="更新后的结果" onClose={vi.fn()} />);
    expect(screen.queryByRole('alert')).toBeNull();
  });
});
