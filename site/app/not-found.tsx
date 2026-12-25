import type { Metadata } from "next";
import { DataCar } from "../components/DataCar.tsx";

export const metadata: Metadata = { title: "Page not found" };

export default function NotFound() {
  return (
    <>
      <div className="opening">
        <h1>This page did not finish</h1>
        <p className="lead">
          There is nothing at this address. <a href="/">See the last race instead</a>.
        </p>
      </div>
      <div className="stopped">
        <DataCar />
      </div>
    </>
  );
}
