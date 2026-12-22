package paddleocr

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestWaitTimeoutDuringRequest(t *testing.T) {
	for _, tc := range []struct {
		name           string
		stallResult    bool
		cancelCaller   bool
		requestTimeout time.Duration
	}{
		{name: "poll timeout during status", requestTimeout: time.Minute},
		{name: "poll timeout during download", stallResult: true, requestTimeout: time.Minute},
		{name: "shorter request timeout", requestTimeout: 250 * time.Millisecond},
		{name: "caller canceled during status", cancelCaller: true, requestTimeout: time.Minute},
	} {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			started := make(chan struct{})
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tc.stallResult && r.URL.Path != "/result" {
					_ = json.NewEncoder(w).Encode(map[string]interface{}{
						"code": 0,
						"data": map[string]interface{}{
							"state":     "done",
							"resultUrl": map[string]string{"jsonUrl": "http://" + r.Host + "/result"},
						},
					})
					return
				}
				close(started)
				if tc.cancelCaller {
					cancel()
				}
				<-r.Context().Done()
			}))
			defer server.Close()
			pollTimeout := initialInterval + time.Second
			client, err := NewClient(WithToken("test"), WithBaseURL(server.URL),
				WithPollTimeout(pollTimeout), WithRequestTimeout(tc.requestTimeout))
			if err != nil {
				t.Fatal(err)
			}
			op := Operation{client: client, JobID: "test-job"}
			_, err = op.Wait(ctx)
			select {
			case <-started:
			default:
				t.Fatal("request did not reach the expected stage")
			}
			if tc.cancelCaller {
				if err != context.Canceled {
					t.Fatalf("got %v, want context.Canceled", err)
				}
				return
			}
			if tc.requestTimeout < pollTimeout {
				var requestErr *RequestTimeoutError
				if !errors.As(err, &requestErr) {
					t.Fatalf("got %T, want RequestTimeoutError", err)
				}
				return
			}
			var pollErr *PollTimeoutError
			if !errors.As(err, &pollErr) {
				t.Fatalf("got %T, want PollTimeoutError", err)
			}
			if pollErr.JobID != op.JobID || pollErr.Elapsed != pollTimeout.Seconds() {
				t.Fatalf("unexpected poll timeout: %+v", pollErr)
			}
		})
	}
}
