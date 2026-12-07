import { useState } from "react";
import { ACK_KEY, DISCLAIMER } from "../lib/disclaimer";

export function DisclaimerBanner() {
  return (
    <div role="note" className="banner" data-testid="disclaimer-banner">
      <strong>Not medical advice.</strong> {DISCLAIMER}
    </div>
  );
}

export function DisclaimerModal() {
  const [ack, setAck] = useState(() => localStorage.getItem(ACK_KEY) === "yes");
  if (ack) return null;
  return (
    <div className="modal-backdrop">
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="disclaimer-title">
        <h2 id="disclaimer-title">Before you start</h2>
        <p>
          Type2predict is an <strong>educational and research tool</strong>. It shows a statistical
          estimate of where glucose <em>might</em> go over the next 6 hours, with a range of
          uncertainty. It is not a medical device.
        </p>
        <ul>
          <li>Do not use it to diagnose, treat, or decide medication or insulin doses.</li>
          <li>It does not raise alarms for low or high glucose.</li>
          <li>Forecasts can be wrong, especially after unlogged meals or activity.</li>
          <li>Your data stays on this computer. Talk to your care team about your glucose.</li>
        </ul>
        <button
          className="primary"
          onClick={() => {
            localStorage.setItem(ACK_KEY, "yes");
            setAck(true);
          }}
        >
          I understand
        </button>
      </div>
    </div>
  );
}
