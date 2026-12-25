import styles from "./Logo.module.css";

/**
 * The logo: a driver's helmet seen from the front. The race line in the visor has two peaks, which are
 * the eyes, and three chart bars are the mouth. app/icon.svg is the same face with less detail.
 */
export function Logo() {
  return (
    <>
      <svg className={styles.helmet} viewBox="0 0 64 64" fill="none" aria-hidden="true">
        <path fill="var(--chalk)" d="M32 2C53 2 62 17 62 34c0 17-8 28-20 28H22C10 62 2 51 2 34 2 17 11 2 32 2z" />
        <path fill="var(--petrol)" d="M22 2h20v20H22z" />
        <path fill="var(--pink)" d="M25 2.400Q32 1.600 39 2.400V22H25z" />
        <path
          fill="var(--pink)"
          stroke="var(--petrol)"
          strokeWidth="4"
          strokeLinejoin="round"
          d="M6.500 25Q32 16 57.500 25q2 10-3 20-22.500 6-45 0-5-10-3-20z"
        />
        <path
          stroke="var(--petrol)"
          strokeWidth="4.500"
          strokeLinecap="round"
          strokeLinejoin="round"
          d="M12.500 38.500H16l6.500-9.500 6.500 9.500h6L42 26.500l6 12h3.500"
        />
        <path fill="var(--petrol)" d="M23.500 55h4v3h-4zM30 53h4v5h-4zM36.500 51h4v7h-4z" />
      </svg>
      <span className={styles.name}>Trackside Labs</span>
    </>
  );
}
