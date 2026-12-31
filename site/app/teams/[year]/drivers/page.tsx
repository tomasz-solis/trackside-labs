import type { Metadata } from "next";
import { Drivers } from "../../../../components/Drivers.tsx";
import { Teammates } from "../../../../components/Teammates.tsx";
import { View } from "../../../../components/Views.tsx";
import { drivers, season, years } from "../../../../lib/data.ts";
import { driversHeadline, driversLead } from "../../../../lib/team.ts";

type Props = { params: Promise<{ year: string }> };

export const dynamicParams = false;
export const generateStaticParams = years;

const find = async ({ params }: Props) => season(Number((await params).year));

export async function generateMetadata(props: Props): Promise<Metadata> {
  const { year } = await find(props);
  return {
    title: `F1 teammates head to head ${year}: qualifying and race pace`,
    description: `Every pair of Formula 1 teammates of ${year} in qualifying and race pace. Then compare any two drivers, and where on the lap each one gains.`,
  };
}

export default async function DriversCompared(props: Props) {
  const all = await find(props);
  return (
    <View path="/drivers" season={all} headline={driversHeadline(all)} lead={driversLead(all)}>
      <Teammates season={all} />
      <Drivers season={all} page={drivers(all.year)} />
    </View>
  );
}
