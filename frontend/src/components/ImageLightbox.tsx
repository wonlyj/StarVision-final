import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';

interface ImageLightboxProps {
  src: string;
  title: string;
  onClose: () => void;
}

export function ImageLightbox({ src, title, onClose }: ImageLightboxProps) {
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const triggerRef = useRef<HTMLElement | null>(null);
  const onCloseRef = useRef(onClose);
  const [loadFailed, setLoadFailed] = useState(false);
  onCloseRef.current = onClose;

  useEffect(() => {
    triggerRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeButtonRef.current?.focus();
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onCloseRef.current();
      } else if (event.key === 'Tab') {
        event.preventDefault();
        closeButtonRef.current?.focus();
      }
    };
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('keydown', handleKeyDown);
      triggerRef.current?.focus();
    };
  }, []);

  useEffect(() => setLoadFailed(false), [src, title]);

  return createPortal(
    <div className="image-lightbox" role="dialog" aria-modal="true" aria-label={title} onClick={(event) => {
      if (event.target === event.currentTarget) onClose();
    }}>
      <div className="image-lightbox-panel">
        <div className="image-lightbox-header">
          <strong>{title}</strong>
          <button ref={closeButtonRef} type="button" onClick={onClose} aria-label={`关闭${title}预览`}>关闭</button>
        </div>
        <div className="image-lightbox-content">
          {loadFailed ? <p className="image-lightbox-error" role="alert">{title}加载失败，请关闭后重试。</p> : <img src={src} alt={title} onError={() => setLoadFailed(true)} />}
        </div>
      </div>
    </div>,
    document.body,
  );
}
