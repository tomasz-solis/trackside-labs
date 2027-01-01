import styles from "./Season.module.css";

export type Chance = { name: string; title: number };

/** How often each one wins the title, best first. Everyone under one percent shares the last row. */
export function Chances({ who, rows, most }: { who: string; rows: readonly Chance[]; most: number }) {
  const shown = rows.filter(({ title }) => title >= 0.01).sort((a, b) => b.title - a.title);
  const rest = rows.length - shown.length;
  const left = 1 - shown.reduce((sum, { title }) => sum + title, 0);
  return (
    <table className={styles.table}>
      <thead>
        <tr>
          <th scope="col">{who}</th>
          <th scope="col" colSpan={2} className={styles.number}>
            Wins the title
          </th>
        </tr>
      </thead>
      <tbody>
        {[...shown, ...(rest ? [{ name: `The other ${rest}`, title: left }] : [])].map(({ name, title }) => (
          <tr key={name}>
            <th scope="row">{name}</th>
            <td className={styles.bar} style={{ width: "60%" }} aria-hidden="true">
              <i style={{ width: `${((100 * title) / most).toFixed(1)}%` }} />
            </td>
            <td className={styles.number}>{Math.round(100 * title)}%</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
