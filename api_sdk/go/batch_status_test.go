package paddleocr

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestGetBatchStatus(t *testing.T) {
	for _, tc := range []struct {
		name    string
		data    string
		wantErr bool
		jobs    int
	}{
		{"missing list", `{}`, true, 0},
		{"null list", `{"extractResult":null}`, true, 0},
		{"object", `{"extractResult":{}}`, true, 0},
		{"empty list", `{"extractResult":[]}`, false, 0},
		{"missing ID", `{"extractResult":[{"state":"pending"}]}`, true, 0},
		{"valid job", `{"extractResult":[{"jobId":"job-1","state":"pending"}]}`, false, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = w.Write([]byte(`{"code":0,"data":` + tc.data + `}`))
			}))
			defer server.Close()
			client, err := NewClient(WithToken("token"), WithBaseURL(server.URL))
			if err != nil {
				t.Fatal(err)
			}

			batch, err := client.GetBatchStatus(context.Background(), "batch-1")
			if tc.wantErr {
				var formatErr *ResponseFormatError
				if !errors.As(err, &formatErr) {
					t.Fatalf("got %v, want ResponseFormatError", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if batch.BatchID != "batch-1" || batch.Jobs == nil || len(batch.Jobs) != tc.jobs {
				t.Fatalf("unexpected batch: %#v", batch)
			}
		})
	}
}
