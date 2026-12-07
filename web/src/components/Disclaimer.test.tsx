import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { ACK_KEY } from "../lib/disclaimer";
import { DisclaimerBanner, DisclaimerModal } from "./Disclaimer";

describe("disclaimers", () => {
  it("banner always states it is not medical advice", () => {
    render(<DisclaimerBanner />);
    expect(screen.getByTestId("disclaimer-banner")).toHaveTextContent(/not medical advice/i);
    expect(screen.getByTestId("disclaimer-banner")).toHaveTextContent(/dosing/i);
  });

  it("first-run modal must be acknowledged and is remembered", async () => {
    const { unmount } = render(<DisclaimerModal />);
    expect(screen.getByRole("dialog")).toHaveTextContent(/not a medical device/i);
    await userEvent.click(screen.getByRole("button", { name: /i understand/i }));
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(localStorage.getItem(ACK_KEY)).toBe("yes");
    unmount();
    render(<DisclaimerModal />);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });
});
