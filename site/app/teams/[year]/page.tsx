import type { Metadata } from "next";
import { Cars } from "../../../components/Cars.tsx";
import { View } from "../../../components/Views.tsx";
import { drivers, season, years } from "../../../lib/data.ts";
import { paceHeadline } from "../../../lib/team.ts";
import { partsOf } from "../../../lib/track.ts";

type Props = { params: Promise<{ year: string }> };

export const dynamicParams = false;
export const generateStaticParams = years;

const find = async ({ params }: Props) => season(Number((await params).year));

export async function generateMetadata(props: Props): Promise<Metadata> {
  const { year } = await find(props);
  return {
    title: `F1 team pace ${year}: qualifying, race and top speed`,
    description: `Every Formula 1 team of ${year} compared in qualifying pace, race pace, top speed and corners, race by race, beside what each track is made of.`,
  };
}

export default async function TeamPace(props: Props) {
  const all = await find(props);
  return (
    <View
      path=""
      season={all}
      headline={paceHeadline(all)}
      lead="Pick two teams, one to measure against, and a race: every chart follows. A team name opens its page."
    >
      <Cars season={all} parts={partsOf(drivers(all.year))} />
    </View>
  );
}
